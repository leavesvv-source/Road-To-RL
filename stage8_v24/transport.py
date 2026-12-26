"""V2.3.1 transport plus the c_extra column and activity counters. One writer per slot."""
from __future__ import annotations
import atexit
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from multiprocessing import connection
from multiprocessing.shared_memory import SharedMemory
import os
import traceback

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
os.environ.setdefault("BALATRO_FAST","1")
import numpy as np
import torch
from stage8_v231.features import build_decision_v231, plan_options
from stage8_v231.plan import PlanResult
from stage8_v231.plan import execute, public_obs
from stage8_v231 import ANTE_REWARDS
from stage2.control import BACK, FREE_ACTION_KINDS, STAKE, is_win_state, verify_tape
from stage7.combat import capture_public_joker_keys
from stage8_v23 import PHASE_TO_GROUP
from stage8_v23.arrange import MAX_PLANS
from stage8_v24 import fast_plan
from stage8_v24.clear_after import EXTRA_DIM, features
from stage8_v24.polish import polish
from jackdaw.core.game import Game, Legality, _from_json


def raw_legal_actions(g):
    """Jackdaw 1.3 emits tape arrays. Restore the optional dataclass default
    without decoding each action and encoding it back to the same JSON."""
    raw=json.loads(g._g.legal_actions(Legality.VANILLA.value))
    for a in raw:
        if len(a)==2 and a[0] in ("BuyAndUse","UseConsumable","PickPackCard"):
            a.append(None)
    return raw


def resolve_action(pack,a_idx,p_idx=0):
    """Execute one entry of the already scored plan table, without rebuilding unused features."""
    a=pack["actions"][a_idx]
    if a[0]=="PlayHand":
        battle=pack["_battle"]
        row=int(pack["_rows"][a_idx])
        plan=battle.plan(row,battle.ids(row)[p_idx])
    else:
        bank=pack["plan_bank"][int(pack["c_plan"][a_idx])]
        plan=PlanResult.from_joker(bank[p_idx]).bind(a)
    assert plan.total_swap_cost<=pack["_budget"]
    return a,plan


def player_view(g,key):
    """Game.player_view without its recursive copy, which only decodes non-finite numbers ("$f")."""
    text=g._g.player_view(key&0xFFFF_FFFF_FFFF_FFFF)
    view=json.loads(text)
    return _from_json(view) if "$f" in text else view


class Episode:
    def __init__(self,seed,saved=None,polish=False):
        self.seed,self.polish=seed,polish
        self.vk=int.from_bytes(hashlib.blake2b(f"v23eval:{seed}".encode(),digest_size=16).digest()[8:],"little")
        self.g=Game.new(BACK,STAKE,seed)
        self.stats=Counter()
        self.tape=[]
        self.cleared=self.decisions=0
        self.a4=None
        self.memory=[]
        self.missed=False
        if saved:
            assert saved["seed"]==seed
            for k in ("tape","cleared","decisions","a4","memory","missed"):
                setattr(self,k,saved[k])
            self.stats.update(saved["stats"])
            for move in self.tape:
                self.g.step(move)
            assert self.g.state_hash()==saved["hash"]
        self.boundaries=0
        self.advance()
        assert self.pack is not None

    def snapshot(self):
        return dict(seed=self.seed,tape=self.tape,cleared=self.cleared,decisions=self.decisions,
                    a4=self.a4,memory=self.memory,missed=self.missed,stats=self.stats,hash=self.g.state_hash())

    def apply(self,act,p):
        g,o=self.g,self.obs
        phase,ante=g.phase.value,int(g.ante)
        combat=phase=="selecting_hand"
        bod=o["game"]["blind_on_deck"]
        self.stats["p_non_id"]+=bool(p.joker_swaps)
        self.stats["combat_cons"]+=combat and act[0] in ("UseConsumable","DirectedDeath")
        self.stats["boosters"]+=act[0]=="OpenBooster"
        self.stats["skips"]+=act[0]=="SkipBlind"
        execute(g,self.tape,o,act,p)
        cleared=combat and g.phase.value=="round_eval"
        if p.certified_lethal and not cleared:
            raise AssertionError(f"false certified lethal {self.seed} at {len(self.tape)}")
        if cleared:
            self.missed=False
            self.stats["blinds"]+=1
            if bod=="Boss":
                self.cleared=max(self.cleared,min(ante,8))
        if cleared or act[0]=="SkipBlind":
            self.boundaries+=1
            i=3*(ante-1)+{"Small":1,"Big":2,"Boss":3}[bod]
            self.stats["reached_blind_idx"]=max(i,self.stats["reached_blind_idx"])

    def advance(self):
        g=self.g
        while True:
            ante=int(g.ante)
            self.won=is_win_state(g.phase.value,ante,bool(g.won))
            if self.won or g.phase.value=="game_over":
                self.pack=None
                return
            self.obs=o=public_obs(player_view(g,self.vk))
            boss=o["game"]["blind_on_deck"]=="Boss"
            if g.phase.value=="blind_select" and boss:
                self.memory=capture_public_joker_keys(o)
            if g.phase.value=="shop" and ante==4 and self.a4 is None:
                self.a4=o["game"]["dollars"]
            if g.phase.value=="selecting_hand" and boss and ante>=8:
                self.stats["boss8"]=1
            self.stats["max_ante"]=max(ante,self.stats["max_ante"])
            raw=raw_legal_actions(g)
            if all(a[0] in FREE_ACTION_KINDS for a in raw):
                # Rare but real: Immolate in a Mega Spectral pack destroys a whole hand of five. The pack
                # still offers a pick, and without a hand it can be neither used nor skipped. Eternal jokers
                # can still change places, which leads nowhere. A lost run.
                self.stats["stuck"]=1
                self.pack=None
                return
            forced,self.pack=build_decision_v231(o,raw,pre_boss_jokers=self.memory,
                max_ante_cleared=self.cleared,game=None if self.decisions%PURITY else g)
            if forced is None:
                b=self.pack["_battle"]
                if b and b.proofs:
                    self.missed=True
                self.pack["c_extra"],self.pack["_now"]=features(o,self.pack["actions"])
                return
            self.apply(*forced)

    def count(self):
        """Shows whether each feature block is alive. Counted per decision taken, so a resume matches."""
        b,x=self.pack["_battle"],self.pack["c_extra"]
        if b:
            self.stats["fights"]+=1
            self.stats["previews"]+=b.meter.used
            self.stats["foreseen"]+=bool(x[:,7].any())
        elif self.pack["phase"] in ("shop","pack_opening"):
            self.stats["shops"]+=1
            self.stats["lifted"]+=bool(x[:,3].any())

    def step(self,a,p):
        self.boundaries=0
        self.decisions+=1
        self.count()
        act,plan=resolve_action(self.pack,int(a),int(p))
        now=self.pack["_now"]
        if self.polish and act[0]=="PlayHand" and now is not None:
            better=polish(self.pack["_battle"],plan,float(now[int(a)]),self.pack["_budget"])
            self.stats["polished"]+=better is not plan
            plan=better
        self.apply(act,plan)
        self.advance()

    def result(self,verify):
        final=self.g.state_hash()
        return dict(self.stats,seed=self.seed,won=self.won,ante=self.stats["max_ante"],
            a4_cash=self.a4,real_mld=int(not self.won and self.missed),cleared=self.cleared,
            decisions=self.decisions,final_hash=final,verified=verify_tape(self.seed,self.tape,final,
            back=BACK,stake=STAKE) if verify else None)


S_COLS={"s_num":("f4",48),"s_type":("u1",),"s_obj":("i2",),"s_slot":("u1",)}
C_COLS={"c_num":("f4",80),"c_kind":("u1",),"c_sel":("u2",),"c_plan":("u1",),"c_obj":("i2",),
        "c_entity_tok":("i2",),"c_grp":("i4",),"c_aux":("i2",),"c_proj":("u1",),"c_extra":("f4",EXTRA_DIM)}
# Indexed by env within the group. Terminal metadata refer to the PRECEDING step.
EID,EP,TICK,PHASE,ANTE,CLEAR,HAND,LIVE,END,AFTER,CROSS,SHOP,CENSOR=range(13)
# Training only. Keeps the JSON snapshot below its fixed shared-memory row.
MAX_TAPE=3000
# Inference waits for 1/LINGER of the workers. Larger batches cost less of the main process.
LINGER=int(os.environ.get("V24_LINGER",4))
# The live game is checked against changes by the feature code on one decision in this many.
PURITY=64


def plan_table(pack):
    # A singleton has exactly zero entropy and logp. All such choices share row zero.
    ranges=np.zeros((len(pack["c_plan"]),2),np.int32)
    ranges[:,1]=1
    rows=[np.zeros((1,32),np.float32)]
    off=1
    b=pack["_battle"]
    for code,bank in enumerate(pack["plan_bank"]):
        if len(bank)==1 or (b and code==0 and b.pure):
            continue
        assert len(bank)<=MAX_PLANS
        ix=np.flatnonzero(pack["c_plan"]==code)
        if b and code==0:
            n,k=len(ix),len(bank)
            base=np.zeros((n,k,32),np.float32)
            for j,jp in enumerate(bank):
                base[:,j,:24]=jp.feat
                base[:,j,29:]=(len(jp.swaps)/10,jp.tag.startswith("copy_"),jp.tag.startswith("dagger_"))
            es=b.batch.scores[pack["_rows"],:,0]
            base[:,:,24]=np.log1p(es)/15
            base[:,:,25]=np.minimum(2,es/b.meter.needed)
            ranges[ix,0]=off+np.arange(n)*k
            ranges[ix,1]=k
            if b.checked:
                checked={r for r,i in b.checked}
                for j in np.flatnonzero(np.isin(pack["_rows"],list(checked))):
                    f=plan_options(pack,int(ix[j]))[1]
                    base[j,:len(f)]=f
                    ranges[ix[j],1]=len(f)
            rows.append(base.reshape(-1,32))
            off+=n*k
        else:
            f=plan_options(pack,int(ix[0]))[1]
            ranges[ix]=off,len(f)
            rows.append(f)
            off+=len(f)
    return ranges,np.concatenate(rows)


class Slot:
    def __init__(self,n,name=None):
        self.n=n
        c,s=n*16384,n*256
        fields={**{k:(dt,s,*dim) for k,(dt,*dim) in S_COLS.items()},
                **{k:(dt,c,*dim) for k,(dt,*dim) in C_COLS.items()},
                "hand_tok_idx":("i2",n,16),"p_feat":("f4",n*7000*MAX_PLANS,32),
                "p_ptr":("i4",c,2),"ptr_p":("i4",n+1),"ptr_c":("i4",n+1),
                "ptr_g":("i4",n+1),"ptr_s":("i4",n+1),"g_n":("i4",c),"g_state":("i4",c),
                "meta":("i8",n,13),"rew":("f4",n),"act":("i4",n,2),
                "result":("u1",n,131072),"save":("u1",n,131072),"failure":("u1",8192)}
        offset=0
        views={}
        for k,(dt,*shape) in fields.items():
            views[k]=(shape,dt,offset)
            offset+=(int(np.prod(shape))*np.dtype(dt).itemsize+63)//64*64
        self.shm=SharedMemory(name=name,create=name is None,size=offset)
        self.a={k:np.ndarray(shape,dt,buffer=self.shm.buf,offset=pos) for k,(shape,dt,pos) in views.items()}

    def close(self,owner):
        self.a.clear()
        try:
            self.shm.close()
        except BufferError:
            pass  # A live traceback may hold a view. A mapped segment can still be unlinked.
        finally:
            if owner:
                self.shm.unlink()

    def put(self,i,ep):
        a=self.a
        pack=ep.pack if ep else None
        ptr,plans=plan_table(pack) if pack else (None,[])
        for key,cols,size in (("c",C_COLS,len(ptr) if pack else 0),("s",S_COLS,len(pack["s_type"]) if pack else 0),
                              ("p",["p_feat","p_ptr"],len(plans)),("g",["g_n","g_state"],len(pack["g_n"]) if pack else 0)):
            starts=a["ptr_"+key]
            start=starts[i]
            end=int(start)+size
            assert end<=len(a[next(iter(cols))]),(key,end)
            starts[i+1]=end
            if not pack:
                continue
            if key=="p":
                a["p_feat"][start:end]=plans
                a["p_ptr"][a["ptr_c"][i]:a["ptr_c"][i+1]]=ptr
            elif key=="g":
                a["g_n"][start:end]=pack["g_n"]
                a["g_state"][start:end]=i
            else:
                for col in cols:
                    a[col][start:end]=pack[col]
        if pack:
            idx=pack["hand_tok_idx"]
            a["hand_tok_idx"][i,:len(idx)]=idx
            a["meta"][i,TICK:LIVE+1]=(ep.decisions,PHASE_TO_GROUP[pack["phase"]],int(ep.g.ante),
                                      ep.cleared,len(idx),1)
        else:
            a["meta"][i,LIVE]=0

    def view(self,i):
        a=self.a
        def get(k):
            return slice(*a["ptr_"+k][i:i+2])
        cs,ss=get("c"),get("s")
        return {**{k:a[k][ss] for k in S_COLS},**{k:a[k][cs] for k in C_COLS},
                "p_ptr":a["p_ptr"][cs],"p_feat":a["p_feat"][get("p")],"g_n":a["g_n"][get("g")],
                "hand_tok_idx":a["hand_tok_idx"][i,:a["meta"][i,HAND]],
                "max_ante_cleared":int(a["meta"][i,CLEAR])}


def write_json(dest,value):
    s=json.dumps(value,separators=(",",":"),default=lambda x:x.item()).encode()
    assert len(s)<dest.size
    dest[:len(s)]=np.frombuffer(s,np.uint8)
    dest[len(s)]=0


def read_json(src):
    return json.loads(src.tobytes().split(b"\0",1)[0])


class Group:
    def __init__(self,slot,ids,total,prefix,seeds,verify,restore,polish):
        self.slot,self.ids,self.total,self.prefix,self.seeds,self.verify=slot,ids,total,prefix,seeds,verify
        self.polish=polish
        self.tolerant=seeds is None  # Evaluation must fail loudly.
        self.games=[]
        for i,eid in enumerate(ids):
            meta=slot.a["meta"][i]
            meta.fill(0)
            meta[EID]=eid
            saved=restore[i] if restore else None
            if saved:
                meta[EP]=saved["episode"]
            self.games.append(self.start(meta,saved))
            slot.put(i,self.games[i])

    def start(self,m,saved=None):
        if self.seeds is not None:
            idx=int(m[EID]+self.total*m[EP])
            if idx>=len(self.seeds):
                return None
            seed=self.seeds[idx]
        else:
            seed=f"{self.prefix}_{m[EID]:04d}_{m[EP]:08d}"
        return Episode(seed,saved,self.polish)

    def advance(self,save):
        a=self.slot.a
        for i,game in enumerate(self.games):
            m=a["meta"][i]
            m[END]=m[CENSOR]=0
            if game:
                before=game.cleared
                m[SHOP]=m[PHASE]==1
                failure=record=None
                try:
                    game.step(*a["act"][i])
                    if self.tolerant and game.pack is not None and len(game.tape)>=MAX_TAPE:
                        failure="truncated"
                except Exception:
                    if not self.tolerant:
                        raise
                    failure=traceback.format_exc()[-2000:]
                if failure:
                    m[AFTER],m[CROSS],m[CENSOR]=before,0,1
                    a["rew"][i]=0
                    record=dict(seed=game.seed,won=False,censored=True,reason=failure,
                                decisions=game.decisions)
                else:
                    m[AFTER],m[CROSS]=game.cleared,game.boundaries
                    a["rew"][i]=sum(ANTE_REWARDS[before:game.cleared])
                    if game.pack is None:
                        m[END]=1
                        record=game.result(self.verify)
                        if self.tolerant and game.won:
                            record["tape"]=game.tape
                if record is not None:
                    write_json(a["result"][i],record)
                    m[EP]+=1
                    self.games[i]=game=self.start(m)
                if save:
                    write_json(a["save"][i],dict(game.snapshot(),episode=int(m[EP])))
            self.slot.put(i,game)


def worker(pipe,names,n,args):
    torch.set_num_threads(1)
    fast_plan.install()
    slots=[]
    try:
        groups=[]
        for j,name in enumerate(names):
            slots.append(Slot(n,name))
            groups.append(Group(slots[j],*args[j]))
            pipe.send_bytes(bytes([j]))
        while True:
            msg=pipe.recv_bytes()[0]
            if msg==255:
                break
            j=msg&1
            groups[j].advance(msg&2)
            pipe.send_bytes(bytes([j]))
    except (EOFError,BrokenPipeError):
        pass
    except BaseException:
        write_json(slots[0].a["failure"],traceback.format_exc()[-6000:])
        pipe.send_bytes(b"!")
    finally:
        pipe.close()
        for slot in slots:
            slot.close(False)


class ABPool:
    """Both groups park on a prepared decision at the horizon barrier."""
    def __init__(self,workers,envs_per_worker,prefix="V24",*,seeds=None,verify=False,restore=None,polish=False):
        assert envs_per_worker>=2 and envs_per_worker%2==0
        self.n=n=envs_per_worker//2
        w=max(workers,1)
        self.width=n*w
        self.total=self.width*2
        self.least=max(1,w//LINGER)
        self.slots=[[],[]]
        self.processes=[]
        self.pipes=[]
        self.local=[]
        self.ready=np.zeros((2,w),bool)  # Groups parked on a prepared decision.
        self.names=[]
        self.closed=False
        atexit.register(self.close)
        ctx=mp.get_context("spawn")
        try:
            for i in range(w):
                args=[]
                names=[]
                for j in range(2):
                    slot=Slot(n)
                    self.slots[j].append(slot)
                    names.append(slot.shm.name)
                    self.names.append(slot.shm.name)
                    first=j*self.width+i*n
                    args.append((range(first,first+n),self.total,prefix,seeds,verify,
                                 restore[first:first+n] if restore else None,polish))
                if workers:
                    pipe,child=ctx.Pipe()
                    p=ctx.Process(target=worker,args=(child,names,n,args),daemon=True)
                    p.start()
                    child.close()
                    self.processes.append(p)
                    self.pipes.append(pipe)
                else:
                    fast_plan.install()
                    self.local=[Group(self.slots[j][0],*args[j]) for j in range(2)]
                    self.ready[:]=True
        except BaseException:
            self.close()
            raise

    def _take(self,i):
        status=self.pipes[i].recv_bytes()[0]
        if status==33:
            raise RuntimeError(read_json(self.slots[0][i].a["failure"]))
        assert not self.ready[status,i]
        self.ready[status,i]=True

    def fresh(self,done,least):
        """Parked groups (j, i) outside `done`. Waits for `least` of them while others are still running."""
        while True:
            for pipe in connection.wait(self.pipes,0):
                self._take(self.pipes.index(pipe))
            found=self.ready&~done
            if found.sum()>=least or self.ready.all():
                return [(int(j),int(i)) for j,i in np.argwhere(found)]
            for pipe in connection.wait(self.pipes):
                self._take(self.pipes.index(pipe))

    def send(self,j,i,actions,save=False):
        assert self.ready[j,i]
        self.slots[j][i].a["act"][:]=actions
        if self.pipes:
            self.ready[j,i]=False
            self.pipes[i].send_bytes(bytes([j+2*int(save)]))
        else:
            self.local[j].advance(save)

    def snapshots(self):
        assert self.ready.all()
        return [read_json(row) for slots in self.slots for s in slots for row in s.a["save"]]

    def close(self):
        if self.closed:
            return
        self.closed=True
        atexit.unregister(self.close)
        for pipe in self.pipes:
            try:
                pipe.send_bytes(b"\xff")
            except OSError:
                pass
            pipe.close()
        for p in self.processes:
            p.join(2)
            if p.is_alive():
                p.terminate()
                p.join()
        self.local.clear()
        for slots in self.slots:
            for slot in slots:
                slot.close(True)

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
