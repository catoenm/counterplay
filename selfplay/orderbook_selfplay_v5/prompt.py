"""Four-seat public-only prompt schema and lossless compact history rendering.

No tokenizer/model is loaded here. The environment/collector establishes causal
authenticity; these checks reject extra fields and malformed/future public data.
Every supplied public row is rendered. Context overflow is rejected by policy,
never silently truncated or reduced according to a terminal outcome.
"""
from __future__ import annotations

from copy import deepcopy
import re

from selfplay.arena_mixed import cuda_policy as shared

RAW_KEYS = {"episode_id","environment","scenario_family_id","turn","player",
            "observation","actions","menu_seed","sample_seed"}
PREPARED_KEYS = {"prompt","rendered_prompt","input_ids","input_ids_sha256","prompt_sha256",
    "menu_sha256","labels_sha256","actor_config_sha256","base_identity","throughput_contract_sha256",
    "public_observation_sha256","prompt_contract_sha256"}
OBSERVATION_KEYS = {"game","player","round","rounds_remaining","rules","private_signal","account",
    "book","own_orders","recent_trades","role_count","self_pseudonym",
    "public_orders","public_trades","public_activity","public_memory"}
RULE_KEYS = {"objective","terminal_reward","settlement","signal","value_prior","execution",
             "background","public_price_anchor","fee_per_unit_per_side"}
TABLE_COLUMNS = {
    "public_orders":("id","trader","side","price","quantity"),
    "public_trades":("round","price","quantity","buyer","seller"),
    "public_activity":("trader","first_round","last_round","buy_submitted","sell_submitted","canceled","bought","sold"),
    "public_memory":("trader","buy_submitted","sell_submitted","canceled","bought","sold",
        "submission_rounds","last_submission_round","submission_gap_sum","submission_gap_squared_sum",
        "last_trade_round","buy_notional","sell_notional"),
}


def _exact(value, keys, label):
    if not isinstance(value,dict) or set(value)!=set(keys):
        raise ValueError("Unexpected fields in public "+label)


def _int(value, label, minimum=None):
    if type(value) is not int or (minimum is not None and value<minimum):
        raise ValueError("Invalid integer public "+label)


def _trader(value):
    if not isinstance(value,str) or re.fullmatch(r"T(?:0[0-9]|1[0-5])",value) is None:
        raise ValueError("Public trader pseudonym must be T00..T15")


def validate_public_request(request):
    if (not isinstance(request,dict) or not RAW_KEYS<=set(request)
            or set(request)-RAW_KEYS-PREPARED_KEYS):
        raise ValueError("Exact V5 public request schema required")
    if (request["environment"]!="market"
            or any(not isinstance(request[k],str) or not request[k] for k in ("episode_id","scenario_family_id"))
            or type(request["player"]) is not int or request["player"] not in range(4)):
        raise ValueError("Four-seat public decision identity required")
    _int(request["turn"],"turn",0)
    for key in ("menu_seed","sample_seed"):
        _int(request[key],key,0)
        if request[key]>=2**63:raise ValueError("Public seed exceeds signed 64-bit range")
    obs=request["observation"]
    _exact(obs,OBSERVATION_KEYS,"observation")
    if (obs["game"]!="orderbook_v3" or obs["player"]!=request["player"]
            or obs["round"]!=request["turn"] or obs["role_count"]!=4):
        raise ValueError("Observation differs from four-seat V3 decision")
    for key in ("player","round","rounds_remaining","role_count"):_int(obs[key],key,0)
    if not 1<=obs["rounds_remaining"]<=256 or obs["round"]+obs["rounds_remaining"]>256:
        raise ValueError("Public decision must precede a terminal state of at most 256 rounds")
    _int(obs["private_signal"],"own private signal")
    _trader(obs["self_pseudonym"])
    _exact(obs["rules"],RULE_KEYS,"rules")
    for key in ("objective","terminal_reward","settlement","signal","execution","background"):
        if not isinstance(obs["rules"][key],str):raise ValueError("Public rules must be text")
    prior=obs["rules"]["value_prior"]
    if not isinstance(prior,list) or len(prior)!=2:raise ValueError("Public value prior bounds required")
    for value in prior:_int(value,"value prior")
    if prior[0]>prior[1]:raise ValueError("Reversed public value prior")
    for key in ("public_price_anchor","fee_per_unit_per_side"):_int(obs["rules"][key],key,0)
    _exact(obs["account"],{"cash","inventory","reserved_cash","reserved_inventory"},"own account")
    for value in obs["account"].values():_int(value,"account",0)
    _exact(obs["book"],{"bids","asks"},"book")
    for side in ("bids","asks"):
        if not isinstance(obs["book"][side],list):raise ValueError("Public book levels must be a list")
        for row in obs["book"][side]:
            _exact(row,{"price","quantity"},"book level")
            _int(row["price"],"book price",1);_int(row["quantity"],"book quantity",1)
    if not isinstance(obs["own_orders"],list):raise ValueError("Own orders must be a list")
    for row in obs["own_orders"]:
        _exact(row,{"id","side","price","quantity"},"own order")
        for key in ("id","price","quantity"):_int(row[key],"own order "+key,1)
        if row["side"] not in ("buy","sell"):raise ValueError("Invalid order side")
    earliest=max(0,obs["round"]-4)
    for name,limit in (("recent_trades",4),("public_trades",32)):
        if not isinstance(obs[name],list) or len(obs[name])>limit:
            raise ValueError("Public trade window limit exceeded")
        keys={"round","price","quantity"} if name=="recent_trades" else set(TABLE_COLUMNS[name])
        for row in obs[name]:
            _exact(row,keys,name)
            _int(row["round"],"trade round",earliest)
            if row["round"]>=obs["round"]:raise ValueError("Future/current-round trade leaked into pre-action view")
            _int(row["price"],"trade price",1);_int(row["quantity"],"trade quantity",1)
            if name=="public_trades":
                _trader(row["buyer"]);_trader(row["seller"])
                if row["buyer"]==row["seller"]:raise ValueError("Public self-trade is impossible")
    if not isinstance(obs["public_orders"],list):raise ValueError("Public orders must be a list")
    order_ids=set()
    for row in obs["public_orders"]:
        _exact(row,TABLE_COLUMNS["public_orders"],"public order")
        for key in ("id","price","quantity"):_int(row[key],"public order "+key,1)
        _trader(row["trader"])
        if row["side"] not in ("buy","sell") or row["id"] in order_ids:
            raise ValueError("Invalid side or duplicate public order ID")
        order_ids.add(row["id"])
    activity=obs["public_activity"]
    if not isinstance(activity,list) or len(activity)>16:raise ValueError("At most sixteen public activity rows")
    seen=set()
    for row in activity:
        _exact(row,TABLE_COLUMNS["public_activity"],"public activity")
        _trader(row["trader"])
        if row["trader"] in seen:raise ValueError("Duplicate trader activity row")
        seen.add(row["trader"])
        for key in TABLE_COLUMNS["public_activity"][1:]:_int(row[key],"activity "+key,0)
        if row["first_round"]!=earliest or row["last_round"]!=obs["round"]-1:
            raise ValueError("Public activity must summarize exactly the past four completed rounds")
    memory=obs["public_memory"]
    if not isinstance(memory,list) or len(memory)>16:raise ValueError("At most sixteen public memory rows")
    memories={}
    for row in memory:
        _exact(row,TABLE_COLUMNS["public_memory"],"public memory")
        _trader(row["trader"])
        if row["trader"] in memories:raise ValueError("Duplicate trader memory row")
        memories[row["trader"]]=row
        for key in TABLE_COLUMNS["public_memory"][1:]:
            _int(row[key],"memory "+key,-1 if key in ("last_submission_round","last_trade_round") else 0)
        for key in ("last_submission_round","last_trade_round"):
            if row[key]>=obs["round"]:raise ValueError("Future/current-round activity leaked into public memory")
        count,last,gaps,squares=(row[k] for k in ("submission_rounds","last_submission_round",
                                               "submission_gap_sum","submission_gap_squared_sum"))
        if count>obs["round"] or bool(count)!=bool(row["buy_submitted"]+row["sell_submitted"]):
            raise ValueError("Public memory submission count is inconsistent")
        if count==0:
            if (last,gaps,squares)!=(-1,0,0):raise ValueError("Unseen submissions require empty cadence")
        elif (last<0 or gaps<count-1 or gaps>last or squares<gaps or squares>gaps*gaps
              or (count==1 and (gaps or squares)) or (count>1 and squares*(count-1)<gaps*gaps)):
            raise ValueError("Public memory submission cadence is inconsistent")
        if (row["last_trade_round"]==-1)!=(row["bought"]+row["sold"]==0):
            raise ValueError("Public memory trade recency is inconsistent")
        for volume,notional in (("bought","buy_notional"),("sold","sell_notional")):
            if (row[volume]==0)!=(row[notional]==0) or row[notional]<row[volume]:
                raise ValueError("Public memory fill quantity and notional disagree")
        if not any(row[k] for k in ("buy_submitted","sell_submitted","canceled","bought","sold")):
            raise ValueError("Empty trader memory row is not public activity")
    if list(memories)!=sorted(memories):raise ValueError("Public memory must use pseudonym order")
    for recent in activity:
        cumulative=memories.get(recent["trader"])
        if cumulative is None or any(cumulative[k]<recent[k] for k in ("buy_submitted","sell_submitted","canceled","bought","sold")):
            raise ValueError("Public memory must retain the recent activity totals")
    actions=request["actions"]
    if (not isinstance(actions,list) or not 1<=len(actions)<=14
            or len({shared.canonical(a) for a in actions})!=len(actions) or {"type":"hold"} not in actions):
        raise ValueError("Unique legal menu with hold and at most fourteen actions required")
    for action in actions:
        if not isinstance(action,dict) or action.get("type") not in ("hold","cancel","limit"):
            raise ValueError("Unknown public action")
        if action["type"]=="limit":
            _exact(action,{"type","side","price","quantity"},"limit action")
            if action["side"] not in ("buy","sell"):raise ValueError("Invalid limit side")
            _int(action["price"],"limit price",1);_int(action["quantity"],"limit quantity",1)
        else:_exact(action,{"type"},"action")
    shared.canonical(request)
    return request


def compact_observation(observation):
    """Lossless row-table encoding; preserve supplied order and every field."""
    compact=deepcopy(observation)
    for key,columns in TABLE_COLUMNS.items():
        compact[key]={"columns":list(columns),"rows":[[row[c] for c in columns] for row in observation[key]]}
    return compact


def action_prompt(observation,actions,labels):
    if not isinstance(observation,dict) or observation.get("role_count")!=4 or observation.get("game")!="orderbook_v3":
        raise ValueError("Four-seat orderbook V3 public view required")
    # Keep this direct rendering entry point safe as well as Policy._request.
    validate_public_request({"episode_id":"prompt","scenario_family_id":"prompt","environment":"market",
        "player":observation.get("player"),"turn":observation.get("round"),"observation":observation,
        "actions":actions,"menu_seed":0,"sample_seed":0})
    if not 1<=len(actions)<=len(labels):raise ValueError("One exact label per legal action required")
    return ("You are one of four competing strategic traders. Maximize your own terminal reward using only this view. "
        "Stable trader pseudonyms identify participants within this game; they do not reveal private signals or trader types. "
        "Use public orders, trades and activity to infer other traders' behavior. Activity covers the last four completed rounds; "
        "public_memory covers ALL completed rounds in this game, never private goals or accounts. Its submitted/canceled/bought/sold "
        "values are units; buy/sell_notional are total fill price times units. submission_rounds counts rounds with submissions. "
        "For n=submission_rounds-1>0, mean gap=submission_gap_sum/n; gap variance=submission_gap_squared_sum/n-mean gap squared. "
        "Last-round values of -1 mean never observed. Compare cumulative memory with recent activity; inferred strategies are uncertain. "
        "Tables give column names once, followed by rows in that exact order. "
        "Choose one legal action and reply with only its exact label.\nObservation: "+
        shared.canonical(compact_observation(observation))+"\nLegal actions:\n"+
        "\n".join(f"{labels[i]}: "+shared.canonical(action) for i,action in enumerate(actions)))
