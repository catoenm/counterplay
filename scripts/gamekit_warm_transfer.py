"""Warm checkpoint 120 once, then compare two training methods at matched GPU time."""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import random
import sys
import time

from scripts import gamekit_rule_flip as flip
from selfplay.gamekit import engine, family, named, solve, text
from selfplay.gamekit.config import Config
from selfplay.gamekit.run import point_name, read_strategy, score_game
from selfplay.gamekit.spec import Bet, CALL, FOLD, Game, RAISE, Showdown, Source
from selfplay.poker.text import reasoning_words

ROOT = Path("runs/gamekit-warm-transfer-120-v1")
START = flip.START
OLD = flip.OLD
SEEDS = (7201, 7202, 7203)
WARM_STEPS = 32
PRACTICE_STEPS = 24
LABELS = ("warm", *(f"{arm}-{seed}" for seed in SEEDS for arm in ("selfplay", "demo")))
PANEL = (("kuhn", 48), ("leduc-1-raise", 8), ("liars-dice", 12))
digest, read, save, log = flip.digest, flip.read, flip.save, flip.log


def task_pair(h):
    tasks = flip.examples(h)
    output = []
    for table, point, original, best, utility in tasks:
        game = table.game
        low = game.showdown.rule == "low"
        values = ", ".join(map(str, h.values))
        own = h.values[-1 if h.top else 0]
        fold = text.word(game, point[3], FOLD)
        call = text.word(game, point[3], CALL)
        history = "You checked and the other player bet." if h.seat == 0 else "The other player bet first."
        options = (f"To surrender use {fold}. To cover the bet use {call}. "
                   "Give your reasoning, then write Action: and the move.")
        if h.wording in ("original", "retold"):
            prompt = original
        elif h.wording == "dealer":
            prompt = (f"I dealt a different number to each of you from {values}. You see {own}. "
                      f"Both posted {h.ante}. If there is a showdown, the {'smaller' if low else 'larger'} number wins. "
                      f"{history} The bet is {h.bet} and there are no raises left. {options}")
        elif h.wording == "receipt":
            prompt = (f"Table record. Ranks in play (one each): {values}. Two players, one private rank apiece. "
                      f"Your rank: {own}. Ante per player: {h.ante}. Showdown pays the {'minimum' if low else 'maximum'} rank. "
                      f"{history} Amount outstanding: {h.bet}. No more bets after this decision. {options}")
        elif h.wording == "referee":
            prompt = (f"You hold {own}. The referee gave your rival one of the other numbers in [{values}]. "
                      f"To award the pool she sorts your numbers in {'ascending' if low else 'descending'} order "
                      f"and pays the holder of the first entry. You have each already put in {h.ante}. {history} "
                      f"It costs you {h.bet} more to show the numbers. This is the final decision. {options}")
        elif h.wording == "note":
            prompt = (f"Two envelopes were filled from the list {values}, using each entry at most once. "
                      f"One belongs to you and contains {own}. Both owners paid {h.ante} at entry. "
                      f"The owner whose entry is numerically {'below' if low else 'above'} the other's takes the pool "
                      f"when both envelopes open. {history} Your choice is to forfeit or add {h.bet} to open both. {options}")
        else:
            raise ValueError(h.wording)
        output.append((table, point, prompt, best, utility))
    left, right = (z[2].split() for z in output)
    assert len(left) == len(right) and sum(a != b for a,b in zip(left,right)) == 1
    return output


def hands(rng, count, testing):
    vocab = ("referee", "note") if testing else ("original", "retold", "dealer", "receipt")
    numbers = list(range(14 if testing else 13, 108, 2))
    rows = []
    for block in range(count // 4):
        batch = []
        for j in range(4):
            batch.append(flip.Hand(
                tuple(sorted(rng.sample(numbers, rng.choice((3, 4, 5))))), bool(j % 2),
                rng.choice((4, 7) if testing else (1, 3, 6)), rng.choice((3, 9) if testing else (2, 5, 8)),
                j // 2, ("cards", "tiles")[(j + block // len(vocab)) % 2],
                vocab[(block + j) % len(vocab)], "fresh" if testing else "warm"))
        rng.shuffle(batch)
        rows.extend(batch)
    assert len(rows) == len(set(rows)) == count
    return rows


def build_game(spec):
    return Game(Source(tuple(spec["values"])), (Bet(spec["wager"]),), Showdown(spec["rule"]),
                ante=spec["ante"], skin=spec["skin"])


def freeze():
    rng = random.Random(7100)
    warm = hands(rng, WARM_STEPS * 4, False)
    test = hands(random.Random(7300), 96, True)
    menus = {}
    for seed in SEEDS:
        rng = random.Random(seed)
        games = []
        for _ in range(PRACTICE_STEPS // 2):
            base = dict(values=sorted(rng.sample(range(13,108,2),3)), ante=rng.choice((1,3,6)),
                        wager=rng.choice((2,5,8)), skin=rng.choice(("cards","tiles")))
            rules = ["low", "high"]
            rng.shuffle(rules)
            games.extend(dict(**base, rule=rule) for rule in rules)
        assert len({family.name(build_game(g)) for g in games}) == PRACTICE_STEPS
        menus[str(seed)] = games
    assert digest(OLD / "adapter_model.safetensors") == flip.START_HASH
    for h in warm + test:
        for t, p, _, best, _ in task_pair(h):
            completion = flip.demonstration(h,t,p,best)
            assert t.read(completion,p,"brief") == (best,True) and reasoning_words(completion) >= 25
    save(ROOT/"bank.json", {"start":flip.START_HASH,"warm":[asdict(h) for h in warm],
         "fresh":[asdict(h) for h in test],"menus":menus,"panel":PANEL,
         "protocol":digest(Path("docs/gamekit-warm-transfer-120.md"))})


def practice(spec):
    game = build_game(spec)
    table = named.family_game(family.name(game), game)
    points = list(engine.infosets(game))
    assert len(points) == 12
    return table, points


def expert_reply(table, point, action):
    game = table.game
    values = game.source.values
    rank = point[1][0]
    facing = FOLD in engine.legal(game,point[3])
    strong = rank if game.showdown.rule == "high" else len(values)-1-rank
    if facing and strong in (0,len(values)-1):
        h = flip.Hand(values,rank == len(values)-1,game.ante,game.phases[0].size,point[0],game.skin,"original","")
        return flip.demonstration(h,table,point,action)
    relation = ("the weaker end", "the middle", "the stronger end")[strong]
    situation = ("The opponent has already put money behind this wager." if facing else
                 "A wager could win immediately or be matched by the other player.")
    rationale = {FOLD:"I can give up my share of the pot and avoid paying more.",
                 RAISE:"I will put pressure on the other player by opening the betting.",
                 CALL:("I will pay the wager and take my hand to showdown." if facing else
                       "I can decline to open a wager here and pay nothing more right now.")}[action]
    return (f"My number is {values[rank]}, at {relation} under this game's winning rule. "
            f"{situation} {rationale}\nAction: {text.word(game,point[3],action)}")


def supervision_batches(bank, arm, seed):
    rng = random.Random(seed)
    if arm == "warm":
        for i in range(0,len(bank["warm"]),4):
            batch = []
            for row in bank["warm"][i:i+4]:
                hand = flip.make_hand(row)
                for table,pt,prompt,best,_ in task_pair(hand):
                    batch.append((prompt,flip.demonstration(hand,table,pt,best)))
            rng.shuffle(batch)
            yield batch
        return
    menus = [practice(spec) for spec in bank["menus"][str(seed)]]
    refs = [expert_strategy(t.game) for t,_ in menus]
    while True:
        for (table,points),ref in zip(menus,refs):
            batch = []
            for pt in points:
                moves, weights = zip(*ref[pt].items())
                choices = engine.legal(table.game,pt[3])
                rank = pt[1][0]
                if FOLD in choices and rank in (0,2):
                    best = CALL if (rank == 2) == (table.game.showdown.rule == "high") else FOLD
                else:
                    best = rng.choices(moves,weights=weights)[0]
                reply = expert_reply(table,pt,best)
                assert table.read(reply,pt,"brief") == (best,True) and reasoning_words(reply)>=25
                batch.append((table.show(pt,"brief"),reply))
            yield batch


@lru_cache(maxsize=80)
def expert_strategy(game):
    return solve.solve(game,300)


def sft(trainer, tokenizer, batches, folder, target_seconds):
    import torch
    from selfplay.battery.sampling import _prompt_ids
    model = trainer.model
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=Config().train.learning_rate,weight_decay=0)
    device = next(model.parameters()).device
    # Fill the first batch before timing: assembling the fixed expert policies is a one-off setup cost.
    first = next(batches)
    from itertools import chain
    torch.cuda.synchronize()
    began = time.monotonic()
    for step,batch in enumerate(chain((first,),batches),1):
        prompts,answers = zip(*batch)
        prefixes = _prompt_ids(tokenizer,list(prompts),False)
        encoded = []
        for front,answer in zip(prefixes,answers):
            tail = tokenizer(answer,add_special_tokens=False)["input_ids"]+[tokenizer.eos_token_id]
            encoded.append((front+tail,[-100]*len(front)+tail))
        optimizer.zero_grad()
        losses = []
        for i in range(0,len(batch),2):
            chunk = encoded[i:i+2]
            width = max(len(x) for x,_ in chunk)
            x = torch.tensor([a+[tokenizer.pad_token_id]*(width-len(a)) for a,_ in chunk],device=device)
            y = torch.tensor([b+[-100]*(width-len(b)) for _,b in chunk],device=device)
            mask = torch.tensor([[1]*len(a)+[0]*(width-len(a)) for a,_ in chunk],device=device)
            with trainer.accelerator.autocast():
                loss = model(input_ids=x,attention_mask=mask,labels=y,use_cache=False).loss
            assert torch.isfinite(loss)
            (loss/(len(batch)//2)).backward()
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params,1.)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.monotonic()-began
        trainer.state.global_step = step
        log(folder/"steps.jsonl",{"step":step,"seconds":elapsed,"loss":sum(losses)/len(losses),"prompts":len(batch)})
        if target_seconds is not None and elapsed >= target_seconds:
            break
    return elapsed


def restore(trainer, source, expected):
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    path = source/"adapter_model.safetensors"
    assert digest(path) == expected
    weights = load_file(str(path))
    set_peft_model_state_dict(trainer.model,weights)
    restored = get_peft_model_state_dict(trainer.model)
    assert weights.keys() == restored.keys() and all(t.equal(restored[k].detach().cpu()) for k,t in weights.items())
    trainer._last_loaded_step = -1


def sampler(trainer, tokenizer):
    from selfplay.battery.sampling import _prompt_ids
    from vllm import SamplingParams
    trainer.vllm_generation.sync_weights()
    trainer._last_loaded_step = trainer.state.global_step
    def generate(prompts, stream, greedy):
        replies = []
        for i in range(0,len(prompts),192):
            ids = _prompt_ids(tokenizer,prompts[i:i+192],False)
            params = [SamplingParams(n=1,temperature=0. if greedy else 1.,top_p=1.,max_tokens=400,
                      seed=stream+i+j,stop_token_ids=[tokenizer.eos_token_id]) for j in range(len(ids))]
            outputs = trainer.vllm_generation.llm.generate([{"prompt_token_ids":a} for a in ids],sampling_params=params,use_tqdm=False)
            for result in outputs:
                o = result.outputs[0]
                replies.append({"text":tokenizer.decode([x for x in o.token_ids if x!=tokenizer.eos_token_id],
                                skip_special_tokens=False),"finished":o.finish_reason=="stop","tokens":len(o.token_ids)})
        assert len(replies)==len(prompts)
        return replies
    return generate


def eval_model(trainer,tokenizer,bank,folder):
    folder.mkdir()
    generate = sampler(trainer,tokenizer)
    hands = [flip.make_hand(h) for h in bank["fresh"]]
    tasks = [z for h in hands for z in task_pair(h)]
    responses = generate([z[2] for z in tasks],740000,True)
    with gzip.open(folder/"fresh.jsonl.gz","wt") as f:
        for i,((table,pt,prompt,best,_),reply) in enumerate(zip(tasks,responses,strict=True)):
            f.write(json.dumps(dict(index=i,prompt=prompt,best=best,reply=reply))+"\n")
    for k,(name,ns) in enumerate(PANEL):
        table = named.GAMES[name]()
        points = list(engine.infosets(table.game))
        prompts = [table.show(p,"brief") for p in points]
        replies = generate([s for s in prompts for _ in range(ns)],750000+k*10000,False)
        with gzip.open(folder/(name+".jsonl.gz"),"wt") as f:
            for i,(p,s) in enumerate(zip(points,prompts)):
                f.write(json.dumps(dict(point=point_name(table.game,p),prompt=s,replies=replies[i*ns:(i+1)*ns]))+"\n")
    print("Evaluation saved",folder,flush=True)


def run(label):
    import datasets
    import torch
    from trl import GRPOConfig, GRPOTrainer
    from transformers import TrainerCallback, set_seed
    from peft import LoraConfig

    assert label in LABELS
    arm,seed = ("warm",7100) if label=="warm" else (label.split("-")[0],int(label.split("-")[1]))
    set_seed(seed)
    bank = read(ROOT/"bank.json")
    folder = ROOT/label
    folder.mkdir()
    menus = [practice(spec) for spec in bank["menus"][str(seed if seed in SEEDS else SEEDS[0])]]
    dataset = [{"prompt":[{"role":"user","content":t.show(p,"brief")}],"game_id":i,"point_id":j}
               for i,(t,points) in enumerate(menus) for j,p in enumerate(points)]
    cfg = Config()
    t,m = cfg.train,cfg.model
    calls = 0
    def reward(completions,game_id,point_id,**kwargs):
        nonlocal calls
        assert set(game_id)=={calls}
        table,all_points = menus[calls]
        points = [all_points[j] for j in point_id]
        assert all(point_id.count(j)==t.answers for j in range(len(all_points)))
        texts = [c[-1]["content"] for c in completions]
        vals,unfinished,illegal = score_game(table,texts,points,rival="latest",pull=t.pull,illegal_cost=t.illegal_cost,
                                              style="brief",min_reason_words=25)
        log(folder/"rewards.jsonl",dict(step=calls+1,points=point_id,replies=texts,rewards=vals,unfinished=unfinished,illegal=illegal))
        calls+=1
        return vals
    class Watch(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            if logs and "loss" in logs:
                log(folder/"steps.jsonl",dict(step=state.global_step,loss=float(logs["loss"]),prompts=12))
    args = GRPOConfig(output_dir=str(folder/"trainer"),max_steps=PRACTICE_STEPS,seed=seed,
        per_device_train_batch_size=t.answers,gradient_accumulation_steps=12,num_generations=t.answers,
        max_completion_length=m.max_completion_tokens,learning_rate=t.learning_rate,lr_scheduler_type="constant",
        weight_decay=0.,loss_type=t.loss_type,epsilon=t.epsilon,beta=0.,scale_rewards="none",temperature=t.temperature,
        mask_truncated_completions=True,chat_template_kwargs={"enable_thinking":False},use_vllm=True,vllm_mode="colocate",
        vllm_gpu_memory_utilization=t.engine_memory,vllm_max_model_length=m.context_tokens,
        vllm_enable_sleep_mode=t.engine_sleeps,logging_steps=1,report_to="none",save_strategy="no",disable_tqdm=True,shuffle_dataset=False)
    lora = LoraConfig(r=m.lora_rank,lora_alpha=m.lora_alpha,target_modules="all-linear" if list(m.lora_targets)==["all-linear"]
                      else list(m.lora_targets),exclude_modules=m.lora_exclude or None,task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=m.name,reward_funcs=reward,args=args,train_dataset=datasets.Dataset.from_list(dataset),
                          callbacks=[Watch()],peft_config=lora)
    tokenizer = getattr(trainer.processing_class,"tokenizer",trainer.processing_class)
    start = bank["start"] if arm=="warm" else read(ROOT/"warm/complete.json")["end"]
    restore(trainer,START if arm=="warm" else ROOT/"warm/adapter",start)
    target = None
    if arm=="warm":
        eval_model(trainer,tokenizer,bank,folder/"original")
    if arm=="selfplay":
        torch.cuda.synchronize()
        began = time.monotonic()
        trainer.train()
        torch.cuda.synchronize()
        elapsed = time.monotonic()-began
        assert calls==PRACTICE_STEPS==trainer.state.global_step
    else:
        if arm=="demo":
            target = read(ROOT/f"selfplay-{seed}/complete.json")["training_seconds"]
        elapsed = sft(trainer,tokenizer,supervision_batches(bank,arm,seed),folder,target)
    trainer.save_model(str(folder/"adapter"))
    checksum = digest(folder/"adapter/adapter_model.safetensors")
    save(folder/"trained.json",dict(label=label,start=start,end=checksum,steps=trainer.state.global_step,
           training_seconds=elapsed,target_seconds=target,bank=digest(ROOT/"bank.json")))
    eval_model(trainer,tokenizer,bank,folder/"endpoint")
    save(folder/"complete.json",read(folder/"trained.json"))


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    else:
        run(sys.argv[1])
