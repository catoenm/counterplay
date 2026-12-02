"""Conditional matched-time comparison of curated and random mixed game-kit self-play."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import random
from statistics import mean
import sys
import time

from scripts import gamekit_rule_flip as files
from scripts import gamekit_warm_transfer as warm
from selfplay.gamekit import engine, family, named, solve, text
from selfplay.gamekit.config import Config
from selfplay.gamekit.run import point_name, score_game, step_points
from selfplay.gamekit.spec import Bet, CHALLENGE, Claims, FOLD, Game, Showdown, Source
from selfplay.poker.game import Rules

ROOT = Path("runs/gamekit-mixed-transfer-120-v1")
OLD = Path("runs/gamekit-warm-transfer-120-v1/recovered/warm/adapter")
START = ROOT / "inputs/warm"
START_HASH = "0b7fc0caba4ff14de180fb932942af0a66991467640bf6131bcdd587ba2cbb95"
SEEDS = (8101, 8102, 8103)
LABELS = ("warm", *(f"{arm}-{s}" for s in SEEDS for arm in (
    ("mixed", "random") if s % 2 else ("random", "mixed"))))
TRAIN_SECONDS = 1440
CAPACITY = 120
POINTS = 24
CANDIDATES = 4
PANEL_SAMPLES = (32, 12, 16)
digest, read, save = files.digest, files.read, files.save


def endpoints():
    kuhn = named._poker("five-rank-3-for-2", Rules(ranks=5, suits=1, ante=2, bets=(3,), raises=1))
    leduc = named._poker("leduc-3-7", Rules(ranks=3, suits=2, ante=2, bets=(3,7), raises=1))
    base_dice = named._liars_dice("dice-2-plus-3", 3, increment=3)
    dice = replace(base_dice.game, phases=(replace(base_dice.game.phases[0], stake=2),))
    def show(point, style):
        return text.render(dice,point,style).replace("You are playing a two-player game for chips.",
                   "You are playing liar's dice against one other player, for chips.",1)
    return [kuhn, leduc, named.Named(base_dice.name, dice, show,
                                     lambda reply, p, style: text.action_of(dice,p,reply,style))]


def decode(spec):
    source = spec["source"]
    source = Source(tuple(source["values"]),tuple(source["names"]),source["copies"],source["hand"])
    phase, = spec["phases"]
    if "size" in phase:
        return Game(source,(Bet(**phase),),Showdown(**spec["showdown"]),ante=spec["ante"],skin=spec["skin"])
    return Game(source,(Claims(phase["kind"],tuple(map(tuple,phase["levels"])),phase["stake"],phase["step"]),),
                None,ante=spec["ante"],skin=spec["skin"])


def design_score(game):
    """Use exact game mechanics alone to favor games whose right response depends on hidden information."""
    uniform = solve.uniform(game)
    values = solve.action_values(game,uniform,uniform)
    option = FOLD if isinstance(game.phases[0],Bet) else CHALLENGE
    gaps = defaultdict(list)
    unit = engine.unit(game)
    for p,q in values.items():
        if option in q:
            gap = (q[option]-max(v for a,v in q.items() if a!=option))/unit
            gaps[p[3]].append(gap)
    # Both options must be better for at least one holding behind the same public history.
    contrast = mean(min(1.,max(0.,min(max(v),-min(v)))) for v in gaps.values())
    bluff = 0.
    if isinstance(game.phases[0],Claims):
        phase = game.phases[0]
        by_hand = defaultdict(list)
        for deal,_ in engine.deals(game):
            by_hand[deal[0]].append(deal)
        # The highest claim is challenged automatically. Only lower claims can bluff a rival into a reply.
        possible = [level for level in phase.levels[:-1]
                    if any(engine.holds(game,phase,level,d,0) for ds in by_hand.values() for d in ds)]
        cells = [not any(engine.holds(game,phase,level,d,0) for d in ds)
                 for ds in by_hand.values() for level in possible]
        bluff = mean(cells) if cells else 0.
    return {"score":contrast+.25*bluff, "reversal":contrast, "private_false_bid_share":bluff}


def freeze(root=ROOT):
    assert digest(OLD/"adapter_model.safetensors")==START_HASH
    root.mkdir(exist_ok=True,parents=True)
    panel = endpoints()
    avoid = {t.game for t in panel}
    archives = family.practice_panels()
    old_panels = [g for games in archives.values() for g in games]
    old_calibration = family.training(4901,160,avoid=old_panels)
    avoid.update(old_panels+old_calibration)
    bank = {}
    for seed in SEEDS:
        rng = random.Random(f"warm-mixed-game-menu-v1-{seed}")
        choice_rng = random.Random(f"warm-mixed-game-choice-v1-{seed}")
        seen = set(avoid)
        sequence = []
        # Shuffle within each pair. All full pairs offer one betting and one claiming update.
        for _ in range(CAPACITY//2):
            shapes = list(family.SHAPES)
            rng.shuffle(shapes)
            for shape in shapes:
                candidates = []
                while len(candidates)<CANDIDATES:
                    g = family.draw(rng,shape,cap=POINTS)
                    if g in seen:
                        continue
                    seen.add(g)
                    candidates.append(g)
                scores = [design_score(g) for g in candidates]
                best = max(range(CANDIDATES),key=lambda i:scores[i]["score"])
                sequence.append({"shape":shape,"games":[asdict(g) for g in candidates],
                                 "design":scores,"mixed":best,"random":choice_rng.randrange(CANDIDATES)})
        bank[str(seed)] = sequence
    save(root/"bank.json",dict(start=START_HASH,seeds=SEEDS,target_seconds=TRAIN_SECONDS,
         protocol=digest(Path("docs/gamekit-mixed-transfer.md")),menus=bank,
         evaluation=[dict(name=t.name,game=asdict(t.game),draws=n) for t,n in zip(panel,PANEL_SAMPLES)]))


def eval_model(trainer,tokenizer,folder):
    folder.mkdir()
    sample=warm.sampler(trainer,tokenizer)
    for i,(table,ns) in enumerate(zip(endpoints(),PANEL_SAMPLES)):
        points=list(engine.infosets(table.game))
        prompts=[table.show(p,"brief") for p in points]
        replies=sample([prompt for prompt in prompts for _ in range(ns)],840000+i*10000,False)
        with gzip.open(folder/(table.name+".jsonl.gz"),"wt") as f:
            for j,(p,prompt) in enumerate(zip(points,prompts)):
                f.write(json.dumps({"point":point_name(table.game,p),"prompt":prompt,"replies":replies[j*ns:(j+1)*ns]})+"\n")


def run(label):
    import datasets
    import torch
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import TrainerCallback,set_seed
    from trl import GRPOConfig, GRPOTrainer

    if label not in LABELS:
        raise ValueError(f"Unknown branch {label}")
    arm, seed = ("warm",SEEDS[0]) if label=="warm" else (label.split("-")[0],int(label.split("-")[1]))
    set_seed(seed)
    root = ROOT/label
    root.mkdir()
    bank = read(ROOT/"bank.json")
    assert bank["start"] == START_HASH and bank["target_seconds"] == TRAIN_SECONDS
    sequence = bank["menus"][str(seed)]
    tables = []
    for item in sequence:
        game = decode(item["games"][item["random" if arm=="warm" else arm]])
        tables.append(named.family_game(family.name(game),game))
    asked = [step_points(t.game,POINTS) for t in tables]
    dataset = [{"prompt":[{"role":"user","content":t.show(p,"brief")}],"game_id":i,"point_id":j}
               for i,(t,points) in enumerate(zip(tables,asked)) for j,p in enumerate(points)]
    cfg = Config()
    train,model = cfg.train,cfg.model
    calls = 0
    def reward(completions,game_id,point_id,**kwargs):
        nonlocal calls
        if set(game_id)!={calls} or any(point_id.count(j)!=train.answers for j in range(POINTS)):
            raise RuntimeError("Incomplete game or unexpected point order")
        table=tables[calls]
        points=[asked[calls][j] for j in point_id]
        outputs=[c[-1]["content"] for c in completions]
        vals,unfinished,illegal=score_game(table,outputs,points,rival="latest",pull=train.pull,
                                illegal_cost=train.illegal_cost,style="brief",min_reason_words=train.min_reason_words)
        with gzip.open(root/"rewards.jsonl.gz","at",compresslevel=1) as f:
            f.write(json.dumps(dict(step=calls+1,game=table.name,indices=point_id,replies=outputs,
                                    rewards=vals,unfinished=unfinished,illegal=illegal))+"\n")
        calls+=1
        return vals

    class Clock(TrainerCallback):
        began = None
        copy_time = 0.
        previous = None
        previous_seconds = 0.
        chosen = None
        chosen_step = None
        steps = None
        bracket = None
        def on_step_end(self,args,state,control,**kwargs):
            torch.cuda.synchronize()
            end=time.monotonic()
            active=end-self.began-self.copy_time
            step=state.global_step
            files.log(root/"clock.jsonl",dict(step=step,seconds=active,game=tables[step-1].name))
            if active>=TRAIN_SECONDS:
                if self.previous is None:
                    raise RuntimeError("No lower endpoint of training time bracket")
                self.bracket=(self.previous_seconds,active)
                use_lower=(TRAIN_SECONDS-self.previous_seconds)<=(active-TRAIN_SECONDS)
                self.chosen=self.previous if use_lower else None
                self.chosen_step=step-1 if use_lower else step
                self.steps=step
                control.should_training_stop=True
            else:
                self.previous={k:v.detach().to(device="cpu",copy=True)
                               for k,v in get_peft_model_state_dict(trainer.model).items()}
                self.previous_seconds=active
            self.copy_time += time.monotonic()-end

    clock=Clock()
    options=GRPOConfig(output_dir=str(root/"trainer"),seed=seed,max_steps=CAPACITY,
        per_device_train_batch_size=train.answers,gradient_accumulation_steps=POINTS,num_generations=train.answers,
        max_completion_length=model.max_completion_tokens,learning_rate=train.learning_rate,lr_scheduler_type="constant",
        weight_decay=0.,loss_type=train.loss_type,epsilon=train.epsilon,beta=0.,scale_rewards="none",temperature=train.temperature,
        mask_truncated_completions=True,chat_template_kwargs={"enable_thinking":False},use_vllm=True,vllm_mode="colocate",
        vllm_gpu_memory_utilization=train.engine_memory,vllm_max_model_length=model.context_tokens,
        vllm_enable_sleep_mode=train.engine_sleeps,logging_steps=1,report_to="none",save_strategy="no",disable_tqdm=True,
        shuffle_dataset=False)
    adapter=LoraConfig(r=model.lora_rank,lora_alpha=model.lora_alpha,
                       target_modules="all-linear" if list(model.lora_targets)==["all-linear"] else list(model.lora_targets),
                       exclude_modules=model.lora_exclude or None,task_type="CAUSAL_LM")
    trainer=GRPOTrainer(model=model.name,reward_funcs=reward,args=options,train_dataset=datasets.Dataset.from_list(dataset),
                        callbacks=[clock],peft_config=adapter)
    tokenizer=getattr(trainer.processing_class,"tokenizer",trainer.processing_class)
    warm.restore(trainer,START,START_HASH)
    receipt=dict(label=label,seed=seed,start=START_HASH,bank=digest(ROOT/"bank.json"),steps=0,end=START_HASH)
    if arm!="warm":
        torch.cuda.synchronize()
        clock.began=time.monotonic()
        trainer.train()
        if clock.bracket is None or calls!=clock.steps or trainer.state.global_step!=clock.steps:
            raise RuntimeError("Matched-time stopping rule did not complete")
        before,after=clock.bracket
        if clock.chosen is not None:
            set_peft_model_state_dict(trainer.model,clock.chosen)
            restored=get_peft_model_state_dict(trainer.model)
            assert restored.keys()==clock.chosen.keys() and all(v.equal(restored[k].detach().cpu()) for k,v in clock.chosen.items())
        trainer._last_loaded_step=-1
        trainer.save_model(str(root/"adapter"))
        receipt.update(steps=clock.chosen_step,issued_steps=clock.steps,
                       selected_seconds=before if clock.chosen is not None else after,
                       bracket_seconds=clock.bracket,observation_seconds=clock.copy_time,
                       end=digest(root/"adapter/adapter_model.safetensors"))
        print("Training finished",receipt,flush=True)
    save(root/"trained.json",receipt)
    eval_model(trainer,tokenizer,root/"endpoint")
    save(root/"complete.json",receipt)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    else:
        run(sys.argv[1])
