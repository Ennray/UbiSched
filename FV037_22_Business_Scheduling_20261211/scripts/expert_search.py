"""Training/reference search, larger root budget than the five-candidate guard."""
from published_rollout import snapshot,proposals,choices,encode,decode,forecast

def expert(env,obs,rule):
    plan=snapshot(env,obs);candidates=[j for _,j in proposals(env,obs,rule,plan)]
    canonical=set()
    for _,_,_,tid,owner,rid in choices(plan):
        if (owner,tid) in canonical:continue
        canonical.add((owner,tid));candidates.append(encode(env,obs,[(owner,tid,rid)]))
    unique=[];seen=set()
    for joint in candidates:
        key=tuple(sorted(decode(env,obs,joint)))
        if key not in seen:unique.append(joint);seen.add(key)
    scores=[forecast(plan,decode(env,obs,j)) for j in unique]
    return unique[max(range(len(unique)),key=lambda i:(round(scores[i],8),-i))]
