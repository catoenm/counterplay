"""Checkpoint-120 mechanism test: solver demonstrations versus the existing game-kit self-play update."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import sys

from selfplay.gamekit import engine, family, named, solve, text
from selfplay.gamekit.config import Config
from selfplay.gamekit.spec import Bet, CALL, FOLD, RAISE, Game, Source, Showdown
from selfplay.gamekit.run import score_game
from selfplay.poker.text import reasoning_words

ROOT=Path("runs/gamekit-rule-flip-120-v1")
START=Path("runs/gamekit/rule-flip-start-0120")
OLD=Path("runs/gamekit-practice-durable-v1/recovered/runs/gamekit/practice-skill-screen-s4901/adapter-0120")
START_HASH="9164479cdfd1386a6306886d57eed644124f9a31450041b46056d8285f086a9e"
STEPS=64
SEEDS=(6101,6102,6103)
ARMS=("solver","selfplay")
BATCH=8


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=1,allow_nan=False)


def log(path,data):
    with path.open("a") as f:
        f.write(json.dumps(data,allow_nan=False)+"\n")


@dataclass(frozen=True)
class Hand:
    values: tuple[int,...]
    top: bool
    ante: int
    bet: int
    seat: int
    skin: str
    wording: str
    stratum: str


def make_hand(d):
    return Hand(**{**d,"values":tuple(d["values"])})


def examples(hand):
    pair=[]
    index=len(hand.values)-1 if hand.top else 0
    history=((RAISE,),) if hand.seat==1 else ((CALL,RAISE),)
    point=(hand.seat,(index,),(),history)
    for rule in ("low","high"):
        game=Game(Source(hand.values),(Bet(hand.bet),),Showdown(rule),ante=hand.ante,skin=hand.skin)
        table=named.family_game(family.name(game),game)
        assert point in engine.infosets(game) and set(engine.legal(game,history))=={CALL,FOLD}
        utility={}
        for action in (CALL,FOLD):
            terminal=engine.step(game,history,action)
            u={engine.payoff(game,terminal,deal)*(1 if hand.seat==0 else -1) for deal,_ in engine.deals(game)
               if engine.infoset(game,deal,history)==point}
            assert len(u)==1
            utility[action]=u.pop()
        best=max(utility,key=utility.get)
        assert utility[CALL]!=utility[FOLD] and (best==CALL)==(hand.top==(rule=="high"))
        prompt=table.show(point,"brief")
        if hand.wording=="retold":
            order="smallest" if rule=="low" else "largest"
            history_words="Your opponent opened." if hand.seat==1 else "You checked; your opponent then opened."
            drop,match=(text.word(game,history,a) for a in (FOLD,CALL))
            prompt=(f"The table has one copy of each number: {', '.join(map(str,hand.values))}. "
                    "You and your opponent each draw one secretly, without replacement. "
                    f"At showdown the {order} number takes the entire pool. Each of you contributes {hand.ante} before play. "
                    f"There is one betting round with an opening wager of {hand.bet}; raising again is impossible. "
                    f"You are player {hand.seat+1} and your number is {hand.values[index]}. {history_words} "
                    f"Giving up ({drop}) forfeits your contribution. Matching ({match}) costs another {hand.bet} and takes you to showdown. "
                    "Explain your decision briefly and finish with a separate line reading Action: followed by your chosen move.")
        pair.append((table,point,prompt,best,utility))
    low,high=[z[2] for z in pair]
    assert low!=high and low.replace("lower","higher").replace("smallest","largest")==high
    assert pair[0][3]!=pair[1][3]
    return pair


def demonstration(hand,table,point,best):
    way="higher" if table.game.showdown.rule=="high" else "lower"
    extremum="greatest" if hand.top else "smallest"
    other="smaller" if hand.top else "larger"
    decision=("Matching will win the entire pot, whichever remaining number the other player has."
              if best==CALL else "Matching will lose additional chips, whichever remaining number the other player has.")
    return (f"The {way} holding wins here. My number is the {extremum} available and there is only one copy, "
            f"so the other player must have a {other} number. {decision}\nAction: {text.word(table.game,point[3],best)}")


def freeze():
    train_numbers=list(range(11,98,2))
    test_numbers=list(range(12,99,2))
    rng=random.Random(62001)
    test=[]
    for seat in (1,0):
        for wording in ("original","retold"):
            for k in range(24):
                test.append(Hand(tuple(sorted(rng.sample(test_numbers,rng.choice([3,4,5])))),bool(k%2),
                                 rng.choice([2,4,7]),rng.choice([3,6,9]),seat,
                                 ("cards","tiles")[k//2%2],wording,f"seat{seat+1}-{wording}"))
    plans={}
    for seed in SEEDS:
        rng=random.Random(seed)
        hands=[]
        for step in range(STEPS):
            batch=[]
            for j in range(BATCH//2):
                h=Hand(tuple(sorted(rng.sample(train_numbers,rng.choice([3,4,5])))),bool(j%2),
                       rng.choice([1,3,6]),rng.choice([2,5,8]),1,rng.choice(("tiles","cards")),"original","practice")
                batch.append(h)
            rng.shuffle(batch)
            hands.extend(batch)
        assert len(set(hands))==len(hands)
        plans[str(seed)]=[asdict(h) for h in hands]
    for row in test+[make_hand(h) for plan in plans.values() for h in plan]:
        for table,point,prompt,best,_ in examples(row):
            reply=demonstration(row,table,point,best)
            assert table.read(reply,point,"brief")==(best,True) and reasoning_words(reply)>=25
    assert len(set(test))==len(test) and digest(OLD/"adapter_model.safetensors")==START_HASH
    save(ROOT/"hands.json",{"train":plans,"eval":[asdict(h) for h in test],"start":START_HASH})


def restore(model):
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    assert digest(START/"adapter_model.safetensors")==START_HASH
    saved=load_file(str(START/"adapter_model.safetensors"))
    set_peft_model_state_dict(model,saved)
    restored=get_peft_model_state_dict(model)
    if saved.keys()!=restored.keys() or any(not v.equal(restored[k].detach().cpu()) for k,v in saved.items()):
        raise ValueError("Starting tensors do not match checkpoint 120")


def evaluate(sample,test,folder,when):
    tasks=[z for row in test for z in examples(row)]
    prompts=[z[2] for z in tasks]
    summary={}
    for mode,count in (("greedy",1),("sampled",4)):
        repeated=[s for s in prompts for _ in range(count)]
        replies=sample(repeated,thinking=False,max_tokens=400,temperature=0.0 if mode=="greedy" else 1.0,seed=None)
        assert len(replies)==len(repeated)
        results=[]
        for i,(table,point,prompt,best,_) in enumerate(tasks):
            answers=[]
            for reply in replies[i*count:(i+1)*count]:
                a,done=table.read(reply["text"],point,"brief")
                answers.append(a if done and reply["finished"] else None)
            log(folder/f"{when}-{mode}.jsonl",{"hand":i//2,"rule":table.game.showdown.rule,"label":best,"actions":answers,
                                               "prompt":prompt,"replies":replies[i*count:(i+1)*count]})
            results.append([a==best for a in answers])
        strata=[h.stratum for h in test]
        together=[mean([a and b for a,b in zip(results[2*i],results[2*i+1])]) for i in range(len(test))]
        summary[mode]={"paired_accuracy":mean(together),"strata":{s:mean(z for z,label in zip(together,strata) if label==s) for s in sorted(set(strata))},
                       "correct_folds":mean(mean(row) for row,t in zip(results,tasks) if t[3]==FOLD),
                       "correct_calls":mean(mean(row) for row,t in zip(results,tasks) if t[3]==CALL)}
    save(folder/f"{when}.json",summary)
    print(when,summary,flush=True)
    return summary


def sft(trainer,tokenizer,records,folder,cfg):
    import torch
    from selfplay.battery.sampling import _prompt_ids
    model=trainer.model
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=cfg.train.learning_rate,betas=(0.9,0.999),weight_decay=0.0)
    device=next(model.parameters()).device
    for step in range(STEPS):
        batch=records[BATCH*step:BATCH*(step+1)]
        prefixes=_prompt_ids(tokenizer,[z[2] for h,z in batch],False)
        encoded=[]
        for ids,(hand,(table,pt,prompt,best,_)) in zip(prefixes,batch):
            target=tokenizer(demonstration(hand,table,pt,best),add_special_tokens=False)["input_ids"]+[tokenizer.eos_token_id]
            encoded.append((ids+target,[-100]*len(ids)+target))
        optimizer.zero_grad()
        losses=[]
        for i in range(0,BATCH,2):
            chunk=encoded[i:i+2]
            width=max(len(ids) for ids,_ in chunk)
            x=torch.tensor([ids+[tokenizer.pad_token_id]*(width-len(ids)) for ids,_ in chunk],device=device)
            y=torch.tensor([ys+[-100]*(width-len(ys)) for _,ys in chunk],device=device)
            att=torch.tensor([[1]*len(ids)+[0]*(width-len(ids)) for ids,_ in chunk],device=device)
            with trainer.accelerator.autocast():
                loss=model(input_ids=x,attention_mask=att,labels=y,use_cache=False).loss
            assert torch.isfinite(loss)
            (loss/(BATCH//2)).backward()
            losses.append(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(params,1.0)
        optimizer.step()
        trainer.state.global_step=step+1
        log(folder/"steps.jsonl",{"step":step+1,"loss":mean(losses)})
        if (step+1)%8==0:print("solver",step+1,flush=True)


def run(arm,seed):
    import torch
    import datasets
    from trl import GRPOConfig,GRPOTrainer
    from transformers import TrainerCallback,set_seed
    from peft import LoraConfig
    from selfplay.battery.sampling import engine_sampler
    assert arm in ARMS and seed in SEEDS
    folder=ROOT/f"{arm}-{seed}"
    folder.mkdir(exist_ok=False)
    set_seed(seed)
    bank=read(ROOT/"hands.json")
    cfg=Config()
    hands=[make_hand(d) for d in bank["train"][str(seed)]]
    records=[]
    rng=random.Random(9000+seed)
    for i in range(0,len(hands),BATCH//2):
        batch=[(h,z) for h in hands[i:i+BATCH//2] for z in examples(h)]
        rng.shuffle(batch)
        records.extend(batch)
    rows=[{"prompt":[{"role":"user","content":z[2]}],"ix":i} for i,(h,z) in enumerate(records)]
    counter=0
    reader=None
    def reward(completions,ix,completion_ids=None,**kwargs):
        nonlocal counter
        counter+=1
        seen=sorted(set(map(int,ix)))
        assert seen==list(range(BATCH*(counter-1),BATCH*counter))
        rewards=[0.0]*len(ix)
        for index in seen:
            where=[j for j,item in enumerate(ix) if int(item)==index]
            assert len(where)==cfg.train.answers
            hand,(table,point,_,best,_)=records[index]
            texts=[completions[j][-1]["content"] for j in where]
            vals,unfinished,illegal=score_game(table,texts,[point]*len(texts),rival="latest",pull=cfg.train.pull,
                    illegal_cost=cfg.train.illegal_cost,style="brief",min_reason_words=cfg.train.min_reason_words)
            parsed=[table.read(t,point,"brief")[0] for t in texts]
            eligible=[a if reasoning_words(t)>=cfg.train.min_reason_words else None for a,t in zip(parsed,texts)]
            ended=[bool(reader.eos_token_id in completion_ids[j]) for j in where] if completion_ids is not None else None
            log(folder/"groups.jsonl",dict(step=counter,index=index,best=best,actions=parsed,eligible=eligible,ended=ended,
                                          rewards=vals,raw=texts,unfinished=unfinished,illegal=illegal))
            for j,v in zip(where,vals):rewards[j]=v
        return rewards
    class Watch(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            if logs and "loss" in logs:
                log(folder/"steps.jsonl",{"step":state.global_step,"loss":float(logs["loss"])})
    t=cfg.train;m=cfg.model
    settings=GRPOConfig(output_dir=str(folder/"trainer"),max_steps=STEPS,seed=seed,per_device_train_batch_size=t.answers,
                        gradient_accumulation_steps=BATCH,num_generations=t.answers,max_completion_length=m.max_completion_tokens,
                        learning_rate=t.learning_rate,lr_scheduler_type="constant",weight_decay=0.0,loss_type=t.loss_type,
                        epsilon=t.epsilon,beta=0.0,scale_rewards="none",temperature=t.temperature,mask_truncated_completions=True,
                        chat_template_kwargs={"enable_thinking":False},use_vllm=True,vllm_mode="colocate",
                        vllm_gpu_memory_utilization=t.engine_memory,vllm_max_model_length=m.context_tokens,
                        vllm_enable_sleep_mode=t.engine_sleeps,logging_steps=1,report_to="none",save_strategy="no",
                        disable_tqdm=True,shuffle_dataset=False)
    lora=LoraConfig(r=m.lora_rank,lora_alpha=m.lora_alpha,target_modules="all-linear" if list(m.lora_targets)==["all-linear"] else list(m.lora_targets),
                    exclude_modules=m.lora_exclude or None,task_type="CAUSAL_LM")
    trainer=GRPOTrainer(model=m.name,reward_funcs=reward,args=settings,train_dataset=datasets.Dataset.from_list(rows),
                        callbacks=[Watch()],peft_config=lora)
    reader=getattr(trainer.processing_class,"tokenizer",trainer.processing_class)
    restore(trainer.model)
    trainer._last_loaded_step=-1
    sample=engine_sampler(trainer,reader)
    test=[make_hand(d) for d in bank["eval"]]
    before=evaluate(sample,test,folder,"before")
    if arm=="selfplay":
        trainer.train()
        assert counter==STEPS
    else:
        sft(trainer,reader,records,folder,cfg)
    assert trainer.state.global_step==STEPS
    trainer.save_model(str(folder/"adapter"))
    checksum=digest(folder/"adapter/adapter_model.safetensors")
    assert checksum!=START_HASH
    after=evaluate(sample,test,folder,"after")
    save(folder/"complete.json",dict(arm=arm,seed=seed,steps=STEPS,start=START_HASH,end=checksum,
                                    bank=digest(ROOT/"hands.json"),before=before,after=after))
    print("Run complete",arm,seed,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":freeze()
    else:run(sys.argv[1],int(sys.argv[2]))
