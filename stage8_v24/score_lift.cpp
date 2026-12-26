// Build strength and clear chances from public cards. No RNG, game object or draw order.
// Joker order is optimal per play, within the position limits of Blueprint and Brainstorm.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "../stage8_v231/fast_score_core.hpp"

namespace {
constexpr int MAX_M=16, MAX_K=32, MAX_J=32, MAX_H=16, PER_TYPE=6, EVERY=1<<20, T=12;
constexpr double STEP_C[T]={10,15,20,20,30,15,25,30,40,35,40,50};
constexpr double STEP_M[T]={1,1,1,2,3,2,2,3,4,3,4,3};
constexpr double BASE_C[T]={5,10,20,30,30,35,40,60,100,120,140,160};
constexpr double BASE_M[T]={1,2,2,3,4,4,4,7,8,12,14,16};
constexpr int STAGE[3]={0,1,3};  // Bit 0: discards are gone. Bit 1: last hand.
// Rule bits 0-3 debuff a suit, in CardInfo::suit_mask order.
enum Rule {R_FACE=16,R_FLINT=32,R_ARM=64,R_PSYCHIC=128,R_CARDS=31};
enum Mode {M_ANY,M_EYE,M_MOUTH};
enum Code {C_ID=255,C_COPYABLE=256,C_COPIER=512,C_DEAD=1024,C_UNCOMMON=2048,C_BRAIN=4096};
enum Extra {SL_SQUARE=100,SL_RUNNER,SL_TROUSERS,SL_BUS,SL_OBELISK,SL_VAMPIRE};
// CardInfo::_pad[0], written by score_lift.py: which enhancement a card carries.
enum Enhanced {E_NONE,E_BONUS,E_MULT,E_WILD,E_GLASS,E_STEEL,E_STONE,E_GOLD,E_LUCKY};
// Ids 1..26 are JokerFlagBits positions plus one. Later ids are scored only in this file.
enum Fx {F_CHAD=5,F_PHOTO,F_BARON,F_MIME,F_SOCK,F_HACK,F_SCARY,F_SMILEY,F_EVEN,F_ODD,F_SCHOLAR,
         F_WALKIE,F_FIB,F_TRIB,F_PAREIDOLIA,F_ARROW,F_ONYX,F_LUSTY,F_GREEDY,F_WRATH,F_GLUT,F_MOON,
         F_SHARP,F_FIST,F_ANCIENT,F_IDOL,F_BLOOD,F_DUSK,F_SELTZER,F_ACROBAT,F_POT,F_DOUBLE,
         F_LOYALTY,F_SUMMIT,F_WEE,F_BASEBALL,F_VAMPIRE,F_BANNER,F_BLUE,F_COUNT};
constexpr uint32_t SHAPE=JF_FOUR_FINGERS|JF_SHORTCUT|JF_SMEARED|JF_SPLASH|JF_PAREIDOLIA|JF_BARON|JF_SHOOT_MOON;
constexpr uint64_t bit(int id){return 1ull<<id;}
// Effects that change which cards are worth playing.
constexpr uint64_t WANTS=bit(F_PHOTO)|bit(F_SOCK)|bit(F_HACK)|bit(F_SCARY)|bit(F_SMILEY)|bit(F_EVEN)|bit(F_ODD)
    |bit(F_SCHOLAR)|bit(F_WALKIE)|bit(F_FIB)|bit(F_TRIB)|bit(F_PAREIDOLIA)|bit(F_ARROW)|bit(F_ONYX)|bit(F_LUSTY)
    |bit(F_GREEDY)|bit(F_WRATH)|bit(F_GLUT)|bit(F_ANCIENT)|bit(F_IDOL)|bit(F_BLOOD)|bit(F_WEE);
// Bit 0 marks Blackboard, which has no effect id. Both make the held cards matter.
constexpr uint64_t BOARD=1,SUITS=bit(F_POT)|bit(F_DOUBLE);
constexpr uint64_t AIMED=bit(F_ANCIENT)|bit(F_IDOL);

struct Job {int32_t line,rule,planet,hold,seen,hands,mode,skip,aim,discards;};
struct Spot {int32_t rule,mode,size,hands,discards,draw,banned,extra_play,extra_drop,loyal,left;};  // left: cards that can still be drawn.
struct Aim {int32_t ancient,rank,suit;};
struct HandClass {int ht=0,a=0,b=0; unsigned mask=0; bool flush=false,straight=false;};
struct Combo {HandClass h; int k=0,n_rest=0,enhanced=0; int32_t idx[5]; int8_t rest[MAX_M]; bool pot=false,twin=false,face=false,exact=false;};  // exact: played as is.
struct Pool {CardInfo card[MAX_M]; int id[MAX_M]; int n=0; unsigned keep=0; std::vector<Combo> combos;};
struct Group {uint32_t flags; int rule,n,aim; uint64_t wants; std::vector<Pool> pools;};
struct Item {JokerOp op{}; int id=0,block=0; double foil=0,holo=0,poly=1; bool uncommon=false;};
struct Line {
    int n[F_COUNT]={};
    Item item[MAX_J];
    int cond[MAX_J];
    int m=0,n_cond=0,blocks=0,lead=-1,lead_id=0;
    double chips=0,add=0,mul=1;
    bool pure=true,blackboard=false;
};
// discards: left at this hand, for Banner. drawn: cards drawn since packing, for Blue Joker.
struct Level {double chips[T],mult[T]; const double* plus1; bool grow[T]; double discards=0,drawn=0;};
// One trigger maps mult to a*mult+own+late. Joker additions are kept apart in late.
struct CardFx {double chips=0,a=1,own=0,late=0; int reps=0; bool face=false; double ha=0,hs=1,hj=1,hx=1; int hreps=1;};
struct Tail {double chips,a,b; unsigned cards=0;};  // cards: held or played along.
struct Entry {double top,factor; unsigned core,uses; int ht,combo;};

inline double ipow(double x,int n){double v=1; while(n-->0) v*=x; return v;}
inline bool black(const CardInfo& c){return !c.is_active_stone&&!c.face_down&&(c.suit_mask&9);}
inline unsigned suits(const CardInfo& c){return c.is_active_stone?0u:c.suit_mask;}
template<class K> void rank_by(int* a,int m,K key){  // Stable, highest key first.
    for(int i=1;i<m;++i) for(int j=i;j>0&&key(a[j])>key(a[j-1]);--j) std::swap(a[j],a[j-1]);
}

// The game scores the whole run, not only the first four or five ranks.
unsigned straight_run(unsigned ranks,int need,bool skip){
    unsigned run=0;
    int len=0;
    bool skipped=false,done=false;
    for(int j=0;j<14;++j){
        const int r=j?j-1:12;  // The Ace counts low first, then high.
        if(ranks>>r&1){++len; skipped=false; run|=1u<<r;}
        else if(skip&&!skipped&&j!=13) skipped=true;
        else{
            if(done) break;
            len=0;
            skipped=false;
            run=0;
        }
        done|=len>=need;
    }
    return done?run:0;
}
struct Tables {
    uint16_t run[4][8192]={};
    uint8_t part[4][8192]={};  // Ranks that can still become a five-card straight.
    Tables(){
        for(int mode=0;mode<4;++mode) for(unsigned r=0;r<8192;++r){
            run[mode][r]=uint16_t(straight_run(r,mode&1?4:5,mode&2));
            if(__builtin_popcount(r)==5&&run[mode][r]==r)
                for(unsigned s=r;;s=(s-1)&r){part[mode][s]=1; if(!s) break;}
        }
    }
};
const Tables tables;
struct Shape {
    bool ff,splash,pareidolia;
    int need,mode;
    explicit Shape(uint32_t flags):ff(flags&JF_FOUR_FINGERS),splash(flags&JF_SPLASH),
        pareidolia(flags&JF_PAREIDOLIA),need(ff?4:5),mode((flags&JF_SHORTCUT?2:0)+(ff?1:0)){}
};

HandClass read_hand(const CardInfo* card,const int32_t* idx,int k,const Shape& sh,bool splash){
    HandClass h;
    int count[13]={},suit[4]={},top=-1,next=-1,fs=-1;
    unsigned ranks=0;
    for(int i=0;i<k;++i){
        const CardInfo& c=card[idx[i]];
        if(c.is_active_stone||c.face_down||c.rank<0) continue;
        ++count[int(c.rank)];
        ranks|=1u<<c.rank;
        for(int s=0;s<4;++s) suit[s]+=c.suit_mask>>s&1;
    }
    for(int r=12;r>=0;--r){
        if(count[r]>h.a){h.b=h.a; next=top; h.a=count[r]; top=r;}
        else if(count[r]>h.b){h.b=count[r]; next=r;}
    }
    for(int s=3;s>=0;--s) if(suit[s]>=sh.need) fs=s;
    const unsigned run=tables.run[sh.mode][ranks];
    h.flush=fs>=0;
    h.straight=run;
    if(h.a>=5) h.ht=h.flush?11:9;
    else if(h.a==3&&h.b==2) h.ht=h.flush?10:6;
    else if(h.flush&&h.straight) h.ht=8;
    else if(h.a==4) h.ht=7;
    else if(h.flush) h.ht=5;
    else if(h.straight) h.ht=4;
    else if(h.a==3) h.ht=3;
    else if(h.a==2) h.ht=h.b==2?2:1;
    for(int i=0;i<k;++i){
        const CardInfo& c=card[idx[i]];
        bool in=splash||c.is_active_stone;
        if(!in&&!c.face_down&&c.rank>=0){
            const bool suited=fs>=0&&(c.suit_mask>>fs&1),ran=run>>c.rank&1;
            switch(h.ht){
                case 4: in=ran; break;
                case 5: in=suited; break;
                case 8: in=suited||ran; break;
                case 2: case 6: case 10: in=c.rank==top||c.rank==next; break;
                default: in=c.rank==top; break;
            }
        }
        if(in) h.mask|=1u<<i;
    }
    return h;
}

// Distinct cards for all four suits, as Flower Pot needs with Wild or Smeared cards.
bool four_suits(const unsigned* m,int k,int suit,unsigned used){
    if(suit==4) return true;
    for(int i=0;i<k;++i)
        if(!(used>>i&1)&&(m[i]>>suit&1)&&four_suits(m,k,suit+1,used|1u<<i)) return true;
    return false;
}
// Held cards and suit facts for a chosen set of scoring cards.
void dress(Combo& x,const CardInfo* card,int n,unsigned avail,bool pareidolia){
    unsigned used=0,mask[5]={};
    for(int j=0;j<x.k;++j){used|=1u<<x.idx[j]; mask[j]=suits(card[x.idx[j]]);}
    x.n_rest=0;
    for(int i=0;i<n;++i) if((avail&~used)>>i&1) x.rest[x.n_rest++]=int8_t(i);
    x.pot=x.k>=4&&four_suits(mask,x.k,0,0);
    x.twin=x.face=false;
    x.enhanced=0;
    for(int i=0;i<x.k;++i){
        const CardInfo& c=card[x.idx[i]];
        if(c.debuff||c.face_down) continue;
        x.enhanced+=c._pad[0]!=E_NONE;
        x.face|=pareidolia||(!c.is_active_stone&&c.rank>=9&&c.rank<=11);
        for(int j=0;j<x.k;++j) x.twin|=i!=j&&!card[x.idx[j]].debuff&&(mask[i]&8)&&(mask[j]&7);
    }
}
// Adds cards that score in any hand: Stones always, every card with Splash.
void widen(Combo& x,const CardInfo* card,const int* order,int n,unsigned avail,const Shape& sh,int limit,bool same_type){
    for(int q=0;q<n&&x.k<limit;++q){
        const int i=order[q];
        if(!(avail>>i&1)||!(card[i].is_active_stone||(sh.splash&&!card[i].face_down))) continue;
        if(std::find(x.idx,x.idx+x.k,i)!=x.idx+x.k) continue;
        x.idx[x.k++]=i;
        const HandClass h=read_hand(card,x.idx,x.k,sh,sh.splash);
        if(same_type&&x.h.ht!=h.ht) --x.k;
        else x.h=h;
    }
}
// Every useful way to add scoring kickers. Fewer can be better (Half Joker), some cards are worth
// more in hand (keep), and a kicker can turn a levelled hand into a weaker type.
template<class F> void kickers(const Combo& core,const CardInfo* card,int n,unsigned avail,unsigned keep,
                               const Shape& sh,uint64_t wants,F&& visit){
    unsigned used=0,extra=0,done[32];
    int made=0,order[MAX_M];
    for(int j=0;j<core.k;++j) used|=1u<<core.idx[j];
    for(int i=0;i<n;++i)
        if((avail&~used)>>i&1&&(card[i].is_active_stone||(sh.splash&&!card[i].face_down))) extra|=1u<<i;
    if(core.k) visit(core);
    if(!extra||core.k>=5) return;
    done[made++]=used;
    // By value, lowest rank first (Raised Fist), red first (Blackboard), new suits first (Flower Pot).
    for(int way=0;way<4;++way){
        if((way==1&&!(wants&bit(F_FIST)))||(way==2&&!(wants&BOARD))||(way==3&&!(wants&SUITS))) continue;
        for(int i=0;i<n;++i) order[i]=i;
        if(way==1) rank_by(order,n,[&](int i){return -int(card[i].rank);});
        if(way==2) rank_by(order,n,[&](int i){return black(card[i])?0:1;});
        if(way==3){
            unsigned seen=0,picked=0;
            for(int j=0;j<core.k;++j) seen|=suits(card[core.idx[j]]);
            for(int i=0;i<n;++i) if((extra>>i&1)&&(suits(card[i])&~seen)){seen|=suits(card[i]); picked|=1u<<i;}
            rank_by(order,n,[&](int i){return picked>>i&1;});
        }
        for(int same=0;same<(sh.splash?2:1);++same) for(int hold=0;hold<(extra&keep?2:1);++hold)
        for(int limit:{5,3}){
            if(limit<=core.k) continue;
            Combo x=core;
            widen(x,card,order,n,avail&~(hold?keep:0u),sh,limit,same&&core.k);
            unsigned set=0;
            for(int j=0;j<x.k;++j) set|=1u<<x.idx[j];
            if(!x.k||std::find(done,done+made,set)!=done+made) continue;
            done[made++]=set;
            visit(x);
        }
    }
}

CardFx effects(const CardInfo& c,const int* n,const Aim& aim,double blood,int stage,int lead=0){
    CardFx f;
    f.hreps=1+c.is_red_seal+n[F_MIME];
    if(c.debuff||c.face_down) return f;
    const int r=c.is_active_stone?-1:c.rank;
    const unsigned s=suits(c);
    f.face=n[F_PAREIDOLIA]||(r>=9&&r<=11);
    double add=0,x=1,front=1;  // Brainstorm forces one factor ahead of the joker additions.
    auto times=[&](int id,double v){x*=ipow(v,n[id]); if(id==lead) front=v;};
    f.chips=c.add_chips;
    double plus=c.add_mult,glass=c.c_xmult;
    if(n[F_VAMPIRE]&&c._pad[0]){  // Vampire strips the enhancement before the card scores.
        const int e=c._pad[0];
        if(e==E_BONUS) f.chips-=30;
        if(e==E_STONE) f.chips+=(c.rank>=0?RANK_CHIPS[int(c.rank)]:7)-50;  // The view hides a Stone's rank.
        if(e==E_MULT||e==E_LUCKY) plus=c.add_mult>=10?10:0;  // Holographic stays.
        glass=1;
    }
    if(f.face){f.chips+=30*n[F_SCARY]; add+=5*n[F_SMILEY];}
    if(r>=0){
        if(r%2==0&&r<=8) add+=4*n[F_EVEN];
        if(r==12||(r%2==1&&r<=7)) f.chips+=31*n[F_ODD];
        if(r==12){f.chips+=20*n[F_SCHOLAR]; add+=4*n[F_SCHOLAR];}
        if(r==2||r==8){f.chips+=10*n[F_WALKIE]; add+=4*n[F_WALKIE];}
        if(r==0||r==1||r==3||r==6||r==12) add+=8*n[F_FIB];
        if(r==0) f.chips+=8*n[F_WEE];
        if(r==10||r==11) times(F_TRIB,2);
        if(r==aim.rank&&(s&aim.suit)) times(F_IDOL,2);
    }
    if(s&1){add+=3*n[F_WRATH]; f.chips+=50*n[F_ARROW];}
    if(s&2){add+=3*n[F_LUSTY]; times(F_BLOOD,blood);}
    if(s&4) add+=3*n[F_GREEDY];
    if(s&8) add+=3*n[F_GLUT]+7*n[F_ONYX];
    if(s&aim.ancient) times(F_ANCIENT,1.5);
    const double own=std::max(1.,glass)*std::max(1.,c.ed_xmult);
    f.a=own*x;
    f.own=plus*(glass>1?1:own)*x;  // Holographic Glass multiplies before it adds.
    f.late=add*x/front;
    f.reps=1+c.is_red_seal+n[F_SELTZER]+(stage&2?n[F_DUSK]:0)+(r>=0&&r<=3?n[F_HACK]:0)+(f.face?n[F_SOCK]:0);
    f.ha=r==10?13.*n[F_MOON]:0;
    f.hs=c.is_steel?1.5:1;
    f.hj=r==11?ipow(1.5,n[F_BARON]):1;
    f.hx=f.hs*f.hj;
    return f;
}

struct Builder {
    const Shape& sh;
    Pool& out;
    int cap;
    uint64_t wants;
    int m=0,ord[MAX_M]={},seen[T]={};
    int32_t sub[5]={};

    void add(int k,const HandClass& h){
        Combo core;
        core.h=h;
        core.k=k;
        std::copy_n(sub,k,core.idx);
        auto put=[&](Combo x){
            dress(x,out.card,out.n,~0u,sh.pareidolia);
            out.combos.push_back(x);
        };
        if(cap==EVERY) put(core);
        else kickers(core,out.card,out.n,~0u,out.keep,sh,wants,put);
        // Four Fingers: a fifth card that does not score can still pair up for joker conditions.
        if(sh.ff&&k==4&&(h.flush||h.straight)) for(int i=0;i<out.n;++i){
            if(std::find(sub,sub+k,i)!=sub+k) continue;
            Combo x=core;
            x.idx[4]=i;
            const HandClass g=read_hand(out.card,x.idx,5,sh,false);
            if(g.ht!=h.ht||g.mask!=15||g.a<=h.a) continue;
            x.h.a=g.a;
            x.h.b=g.b;
            dress(x,out.card,out.n,~(1u<<i),sh.pareidolia);
            out.combos.push_back(x);
            break;
        }
    }
    // Only subsets whose every card scores. Kickers are chosen later, with the held cards.
    void visit(int start,int k,unsigned ranks,unsigned common,unsigned counts){
        for(int p=start;p<m;++p){
            const CardInfo& c=out.card[ord[p]];
            const int len=k+1;
            sub[k]=ord[p];
            const unsigned sm=c.suit_mask,r=ranks|1u<<c.rank,s=common&sm;
            const unsigned q=counts+((sm&1)|(sm&2)<<3|(sm&4)<<6|(sm&8)<<9);
            const int d=__builtin_popcount(r);
            const bool suited=(q+(8-sh.need)*0x1111u)&0x8888u;
            if(d==1||(d==2&&len>=4)||(len>=sh.need&&(suited||tables.run[sh.mode][r]))){
                const HandClass h=read_hand(out.card,sub,len,sh,false);
                if(h.mask==(1u<<len)-1&&seen[h.ht]<cap){
                    ++seen[h.ht];
                    add(len,h);
                }
            }
            if(len<5&&(sh.ff||d<=2||s||(d==len&&tables.part[sh.mode][r]))) visit(p+1,len,r,s,q);
        }
    }
};

CardInfo cursed(CardInfo c,int rule,bool pareidolia){
    const bool stone=c.is_active_stone,face=pareidolia||(!stone&&c.rank>=9&&c.rank<=11);
    if((!stone&&(c.suit_mask&rule&15))||((rule&R_FACE)&&face)){
        c.debuff=1;
        if(stone){c.is_active_stone=0; c.rank=-1; c.suit_mask=0;}
    }
    return c;
}

// Cards are ordered by what they add for this set of jokers, so the cap keeps the best plays.
void build(const CardInfo* raw,int n,uint32_t flags,int rule,uint64_t wants,const Aim& aim,double blood,int cap,Pool& out){
    const Shape sh(flags);
    int have[F_COUNT],o[MAX_M];
    CardInfo card[MAX_M];
    double v[MAX_M];
    for(int i=0;i<F_COUNT;++i) have[i]=wants>>i&1;
    for(int i=0;i<n;++i){
        card[i]=cursed(raw[i],rule,sh.pareidolia);
        const CardFx f=effects(card[i],have,aim,blood,0);
        v[i]=f.reps?f.reps*(f.chips/100+(f.own+f.late)/15+std::log(f.a))+(f.face&&have[F_PHOTO]?.35:0)
                   :card[i].face_down?-2000.:card[i].rank-1000.;
        o[i]=i;
    }
    rank_by(o,n,[&](int i){return v[i];});
    out.n=n;
    out.combos.clear();
    for(int i=0;i<n;++i){out.card[i]=card[o[i]]; out.id[i]=o[i];}
    out.keep=0;
    Builder b{sh,out,cap,wants};
    bool any=false,stone=false;
    for(int i=0;i<n;++i){
        const CardInfo& c=out.card[i];
        if(!c.debuff&&!c.face_down&&(c.is_steel||((flags&JF_BARON)&&c.rank==11)||((flags&JF_SHOOT_MOON)&&c.rank==10)))
            out.keep|=1u<<i;
        stone|=c.is_active_stone;
        if(c.face_down||c.is_active_stone||c.rank<0) continue;
        b.ord[b.m++]=i;
        any|=out.keep>>i&1;
    }
    if(cap==EVERY||stone) b.add(0,HandClass{});
    b.visit(0,0,0,15,0);
    auto again=[&](auto key){
        std::fill_n(b.seen,T,0);
        rank_by(b.ord,b.m,key);
        b.visit(0,0,0,15,0);
    };
    if(cap<EVERY){  // More passes, for plays chosen by what they leave in hand.
        if(any) again([&](int i){return out.keep>>i&1?0:1;});
        if(wants&bit(F_FIST)) again([&](int i){return -int(out.card[i].rank);});
        if(wants&BOARD) again([&](int i){return black(out.card[i])?0:1;});
    }
    if(out.combos.empty()){  // Only face-down or rankless cards: nothing here can score.
        Combo x;
        dress(x,out.card,n,~0u,sh.pareidolia);
        out.combos.push_back(x);
    }
}

void settle(Line& l){
    const double ball=ipow(1.5,l.n[F_BASEBALL]);
    bool others_add=false,lead_mul=false;
    for(int i=0;i<l.m;++i){
        Item& x=l.item[i];
        if(x.uncommon) x.poly*=ball;
        const int op=int(x.op.op);
        const bool on=op!=int(OP_NONE);
        const bool add=x.holo>0||(on&&x.op.dm>0)||op==int(OP_SUPERNOVA)||op==SL_TROUSERS||op==SL_BUS||x.id==F_SUMMIT;
        const bool mul=x.poly>1||(on&&x.op.dx>1)||op==int(OP_BLACKBOARD)||op==SL_OBELISK||op==SL_VAMPIRE
            ||x.id==F_POT||x.id==F_DOUBLE||x.id==F_ACROBAT||x.id==F_LOYALTY;
        if(add&&mul) l.pure=false;
        others_add|=add&&x.block!=l.lead;
        lead_mul|=mul&&x.block==l.lead;
        l.blackboard|=op==int(OP_BLACKBOARD);
    }
    if(others_add&&lead_mul) l.pure=false;
    if(!l.pure) return;
    for(int i=0;i<l.m;++i){  // Pure lines need no ordering: additions first, factors last.
        const Item& x=l.item[i];
        const int op=int(x.op.op);
        l.chips+=x.foil;
        l.add+=x.holo;
        l.mul*=x.poly;
        if(op==int(OP_CONST)){
            l.chips+=x.op.dc;
            l.add+=x.op.dm;
            if(x.op.dx>1) l.mul*=x.op.dx;
        }else if(op!=int(OP_NONE)||(x.id>=F_ACROBAT&&x.id<=F_SUMMIT)) l.cond[l.n_cond++]=i;
    }
}

// Blueprint sits directly left of its target. Brainstorm needs its target leftmost.
// Joined: the Blueprint copies the Brainstorm beside it, so both copies can come last.
Line resolve(const EvalContext& c,const int32_t* code,int skip,const std::vector<int>& copiers,
             const std::vector<int>& to,bool joined){
    Line l;
    auto place=[&](int body,int src,int block){
        Item& x=l.item[l.m++];
        const JokerOp& e=c.jokers[body];
        x.foil=e.ed_foil?50:0;
        x.holo=e.ed_holo?10:0;
        x.poly=e.ed_poly?1.5:1;
        x.uncommon=code[body]&C_UNCOMMON;
        x.block=block;
        if(src<0) return;
        x.op=c.jokers[src];
        x.id=code[src]&C_ID;
        if(x.id>=F_SHARP&&x.id<=F_SUMMIT) x.op.op=OP_NONE;
        ++l.n[x.id];
    };
    auto brain=[&](size_t q){return bool(code[copiers[q]]&C_BRAIN);};
    int target=-1,tail=-1;
    for(size_t q=0;q<copiers.size();++q) if(brain(q)) target=to[q];
    auto moved=[&](size_t q){return to[q]<0||(joined&&to[q]==target);};
    for(int j=0;j<c.n_jokers;++j){
        if(j==skip||(code[j]&(C_DEAD|C_COPIER))) continue;
        const int block=l.blocks++;
        if(j==target){l.lead=block; l.lead_id=code[j]&C_ID;}
        for(size_t q=0;q<copiers.size();++q)
            if(to[q]==j&&!brain(q)&&!moved(q)) place(copiers[q],j,block);
        place(j,j,block);
    }
    for(size_t q=0;q<copiers.size();++q) if(!brain(q)&&moved(q)){
        if(tail<0) tail=l.blocks++;
        place(copiers[q],to[q],tail);
    }
    for(size_t q=0;q<copiers.size();++q) if(brain(q)){
        const int block=tail>=0?tail:l.blocks++;
        tail=-1;
        place(copiers[q],to[q],block);
    }
    settle(l);
    return l;
}

// Visits every useful assignment of copiers to targets. visit returns the value of a line.
template<class F> void assignments(const EvalContext& c,const int32_t* code,int skip,F&& visit){
    std::vector<int> copiers,targets;
    bool brain=false,blue=false;
    for(int j=0;j<c.n_jokers;++j){
        if(j==skip||(code[j]&C_DEAD)) continue;
        if(code[j]&C_COPIER){
            copiers.push_back(j);
            (code[j]&C_BRAIN?brain:blue)=true;
        }else if((code[j]&C_COPYABLE)&&((code[j]&C_ID)||c.jokers[j].op!=OP_NONE)) targets.push_back(j);
    }
    auto run=[&](const std::vector<int>& to){
        double v=visit(resolve(c,code,skip,copiers,to,false));
        if(brain&&blue) v=std::max(v,visit(resolve(c,code,skip,copiers,to,true)));
        return v;
    };
    run(std::vector<int>(copiers.size(),-1));  // No copy leaves the order free.
    if(copiers.empty()||targets.empty()) return;
    int lead=targets[0];
    double top=-1;
    for(int t:targets){
        const double v=run(std::vector<int>(copiers.size(),t));
        if(v>top){top=v; lead=t;}
    }
    if(copiers.size()<2) return;
    for(int t:targets) if(t!=lead) for(size_t q=0;q<copiers.size();++q){
        std::vector<int> to(copiers.size(),lead);
        to[q]=t;
        int first=-1;
        bool legal=true;  // Every Brainstorm copies the same leftmost joker.
        for(size_t r=0;r<copiers.size();++r) if(code[copiers[r]]&C_BRAIN){
            legal&=first<0||first==to[r];
            first=to[r];
        }
        if(legal) run(to);
    }
}

void fire(const Item& it,const Combo& x,int len,bool dark,int stage,const Level& lv,double& chips,double& add,double& mul){
    const JokerOp& o=it.op;
    const HandClass& h=x.h;
    bool on=false;
    switch(int(o.op)){
        case int(OP_CONST): on=true; break;
        case int(OP_COND_PAIR): on=h.a>=2; break;
        case int(OP_COND_THREE): on=h.a>=3; break;
        case int(OP_COND_TWO_PAIR): on=h.a>=2&&h.b>=2; break;
        case int(OP_COND_FOUR): on=h.a>=4; break;
        case int(OP_COND_STRAIGHT): on=h.straight; break;
        case int(OP_COND_FLUSH): on=h.flush; break;
        case int(OP_COND_HALF): on=len<=3; break;
        case int(OP_SUPERNOVA): add+=lv.plus1[h.ht]; break;
        case int(OP_BLACKBOARD): if(dark) mul*=3; break;
        case SL_SQUARE: chips+=o.dc+((x.exact?len==4:len<=4)?4:0); break;  // A free kicker can pad to four.
        case SL_RUNNER: chips+=o.dc+(h.straight?15:0); break;
        case SL_TROUSERS: add+=o.dm+(h.a>=2&&h.b>=2?2:0); break;
        case SL_BUS: if(!x.face) add+=o.dm+1; break;
        case SL_OBELISK: if(lv.grow[h.ht]) mul*=o.dx+.2; break;
        case SL_VAMPIRE: mul*=o.dx+.1*x.enhanced; break;
        default: break;
    }
    if(on){
        chips+=o.dc;
        add+=o.dm;
        if(o.dx>1) mul*=o.dx;
    }
    switch(it.id){
        case F_POT: if(x.pot) mul*=3; break;
        case F_DOUBLE: if(x.twin) mul*=2; break;
        case F_ACROBAT: if(stage&2) mul*=3; break;
        case F_SUMMIT: if(stage&1) add+=15; break;
        case F_LOYALTY: mul*=1.5; break;  // X4 on every sixth hand, on average.
        default: break;
    }
}

// Held cards map mult to ha*mult+hb before the jokers act.
Tail tail(const Line& l,const Level& lv,const Combo& x,int len,bool dark,double ha,double hb,int stage,double tx){
    double chips=l.chips+30*l.n[F_BANNER]*lv.discards-2*l.n[F_BLUE]*lv.drawn,a=1,b=0;
    if(l.pure){
        double add=l.add,mul=l.mul;
        for(int i=0;i<l.n_cond;++i) fire(l.item[l.cond[i]],x,len,dark,stage,lv,chips,add,mul);
        a=mul;
        b=add*mul;
    }else{
        double A[MAX_J],B[MAX_J],key[MAX_J];
        int order[MAX_J],m=0;
        std::fill_n(A,l.blocks,1.);
        std::fill_n(B,l.blocks,0.);
        for(int i=0;i<l.m;++i){
            const Item& it=l.item[i];
            double add=it.holo,mul=1;
            chips+=it.foil;
            fire(it,x,len,dark,stage,lv,chips,add,mul);
            mul*=it.poly;
            A[it.block]*=mul;
            B[it.block]=(B[it.block]+add)*mul;
        }
        auto apply=[&](int k){b=b*A[k]+B[k]; a*=A[k];};
        if(l.lead>=0) apply(l.lead);
        for(int k=0;k<l.blocks;++k){
            if(k==l.lead||(A[k]==1&&B[k]==0)) continue;
            key[k]=A[k]>1?B[k]/(A[k]-1):1e300;  // Exchange argument: descending keys are optimal.
            order[m++]=k;
        }
        rank_by(order,m,[&](int k){return key[k];});
        for(int i=0;i<m;++i) apply(order[i]);
    }
    return {chips,ha*a*tx,(hb*a+b)*tx};
}

Tail keep(const Pool& p,const CardFx* f,const Line& l,const Level& lv,const Combo& x,const int* held,int m,
          int len,int stage,double tx){
    int low=99,raised=-1;
    bool dark=true;
    for(int q=0;q<m;++q){
        const CardInfo& c=p.card[held[q]];
        dark&=black(c);
        if(l.n[F_FIST]&&!c.is_active_stone&&!c.face_down&&c.rank>=0&&c.rank<low) low=c.rank;
    }
    double a=1,b=0;
    auto act=[&](int i,double add){  // Steel acts before the jokers do.
        for(int r=0;r<f[i].hreps;++r){a*=f[i].hx; b=b*f[i].hx+add*f[i].hj;}
    };
    unsigned tied=0;
    if(low<99) for(int q=0;q<m;++q){  // Raised Fist takes the last of several lowest cards.
        const CardInfo& c=p.card[held[q]];
        if(c.rank!=low||c.is_active_stone||c.face_down) continue;
        tied|=1u<<held[q];
        if(!c.debuff&&(raised<0||f[held[q]].hreps>f[raised].hreps)) raised=held[q];
    }
    if(raised<0) tied=0;
    auto kind=[&](int i){return f[i].hx>1?f[i].ha>0?1:2:0;};
    for(int pass=0;pass<3;++pass){  // Additions, mixed cards, then factors.
        for(int q=0;q<m;++q) if(!(tied>>held[q]&1)&&kind(held[q])==pass) act(held[q],f[held[q]].ha);
        if(pass!=1||raised<0) continue;
        for(int q=0;q<m;++q) if((tied>>held[q]&1)&&held[q]!=raised) act(held[q],f[held[q]].ha);
        act(raised,f[raised].ha+2*RANK_CHIPS[low]*l.n[F_FIST]);
    }
    return tail(l,lv,x,len,dark,a,b,stage,tx);
}

// Can `need` cards that are neither scoring nor held be played along without changing the hand?
bool padded(const Pool& p,const Combo& x,unsigned& held,int need,const Shape& sh){
    if(need<=0) return true;
    const unsigned kept=held;
    Combo y=x;
    for(int r=x.n_rest-1;r>=0&&need>0;--r){
        if(kept>>x.rest[r]&1) continue;
        y.idx[y.k]=x.rest[r];
        const HandClass h=read_hand(p.card,y.idx,y.k+1,sh,sh.splash);
        if(h.ht==x.h.ht&&h.mask==(1u<<x.k)-1){++y.k; --need; held|=1u<<x.rest[r];}
    }
    return need<=0;
}

// Held-card choices. Kickers may leave the hand, up to five played cards in total.
constexpr int MAX_TAILS=40;
int holds(const Pool& p,const CardFx* f,const Line& l,const Level& lv,const Combo& x,int hold,bool five,
          int stage,double tx,const Shape& sh,Tail* out){
    const bool fist=l.n[F_FIST],special=l.blackboard||fist;
    const int lo=std::max(0,hold-5),hi=five?lo:hold-x.k;
    int made=0,rest[MAX_M];
    auto option=[&](int target,bool only){
        int held[MAX_M],n=0;
        unsigned set=0;
        for(int i=0;i<x.n_rest&&n<target;++i) if(!only||black(p.card[rest[i]])){
            held[n++]=rest[i];
            set|=1u<<rest[i];
        }
        if(special&&n<target) return;
        const int need=five?5-x.k:special?hold-x.k-n:0;
        if(made==MAX_TAILS||!padded(p,x,set,need,sh)) return;
        out[made]=keep(p,f,l,lv,x,held,n,x.k+need,stage,tx);
        out[made++].cards=set;
    };
    auto useful=[&](int i){return f[i].hx>1?2:f[i].ha>0?1:0;};
    std::copy_n(x.rest,x.n_rest,rest);
    if(!special){
        int g=0;
        for(int i=0;i<x.n_rest;++i) g+=useful(rest[i])>0;
        rank_by(rest,x.n_rest,useful);
        option(std::min(g,hi),false);
        return made;
    }
    bool any=false;
    int dark=0;
    for(int i=0;i<x.n_rest;++i){any|=useful(rest[i])>0; dark+=black(p.card[rest[i]]);}
    for(int way=fist&&!any?1:0;way<(fist?2:1);++way){
        rank_by(rest,x.n_rest,[&](int i){
            const CardInfo& c=p.card[i];
            const int r=c.face_down||c.is_active_stone?20:int(c.rank);  // These never lower the fist.
            return way?r:useful(i)*1000+(l.blackboard&&black(c)?100:0)+(fist?r:0);
        });
        option(hi,false);
        // Holding fewer cards only helps by raising the lowest rank.
        if(fist) for(int target=hi-1;target>=lo;--target)
            if(target<x.n_rest&&(!target||p.card[rest[target]].rank!=p.card[rest[target-1]].rank)) option(target,false);
        if(!l.blackboard) continue;
        const int most=std::min(hi,dark);
        for(int target=most;target>=(fist?lo:std::max(lo,most));--target) option(target,true);
    }
    return made;
}

// Best score of one scoring set. With fixed > 0 the held cards and play size are given.
double value(const Pool& p,const CardFx* f,const Line& l,const Level& lv,const Combo& x,int hold,bool five,
             int stage,double tx,const Shape& sh,int fixed=0,unsigned* cards=nullptr,double* factor=nullptr){
    Tail tails[MAX_TAILS];
    int nt=1;
    if(fixed){
        int held[MAX_M];
        std::copy_n(x.rest,x.n_rest,held);
        tails[0]=keep(p,f,l,lv,x,held,x.n_rest,fixed,stage,tx);
    }else nt=holds(p,f,l,lv,x,hold,five,stage,tx,sh,tails);
    int order[5];
    std::copy_n(x.idx,x.k,order);
    rank_by(order,x.k,[&](int i){return f[i].a>1?(f[i].own+f[i].late)/(f[i].a-1):1e300;});
    const int spins=l.n[F_CHAD]||l.n[F_PHOTO]?x.k:0;
    double best=0;
    for(int s=-1;s<spins;++s){  // Try each card in front when position matters.
        double chips=lv.chips[x.h.ht],mult=lv.mult[x.h.ht];
        bool first=true,face=false;
        auto hit=[&](int i){
            const CardFx& c=f[i];
            const int reps=c.reps?c.reps+(first?2*l.n[F_CHAD]:0):0;
            first=false;
            double a=c.a,b=c.own+c.late;
            if(c.face&&!face){  // Photograph applies to every retrigger of this card.
                face=true;
                const double ph=ipow(2,l.n[F_PHOTO]);
                a*=ph;
                b=c.own*ph+c.late*(l.lead_id==F_PHOTO?ph/2:ph);
            }
            for(int r=0;r<reps;++r){chips+=c.chips; mult=a*mult+b;}
        };
        if(s>=0) hit(order[s]);
        for(int j=0;j<x.k;++j) if(j!=s) hit(order[j]);
        for(int t=0;t<nt;++t){
            const double m=tails[t].a*mult+tails[t].b,v=(chips+tails[t].chips)*m;
            if(v>best){best=v; if(cards){*cards=tails[t].cards; *factor=m;}}
        }
    }
    return best;
}

// Best score per pool and hand type.
void fill_table(const Line& l,const Level& lv,const Job& jb,const Aim* aim,double blood,
                const std::vector<Pool>& pools,int stage,const double* tx,const Shape& sh,double* tab){
    for(size_t q=0;q<pools.size();++q){
        const Pool& p=pools[q];
        double* row=tab+q*T;
        std::fill_n(row,T,0.);
        CardFx f[MAX_M];
        for(int i=0;i<p.n;++i) f[i]=effects(p.card[i],l.n,aim[q],blood,stage,l.lead_id);
        for(const Combo& x:p.combos) if(x.k<=jb.hold)
            row[x.h.ht]=std::max(row[x.h.ht],value(p,f,l,lv,x,jb.hold,jb.rule&R_PSYCHIC,stage,tx[x.h.ht],sh));
    }
}

// Play h consecutive pools. Handles Card Sharp, The Eye, The Mouth and last-hand effects.
double blind(const double (*tab)[MAX_K*T],const int* map,int K,int s,int h,int mode,double sharp){
    auto row=[&](int j){return tab[map[j==h-1?2:j?1:0]]+T*((s+j)%K);};
    double commit=0;
    for(int t=0;t<T;++t){
        double v=0;
        bool played=false;
        for(int j=0;j<h;++j){
            const double e=row(j)[t];
            v+=e*(played?sharp:1);
            played|=e>0;
        }
        commit=std::max(commit,v);
    }
    if(mode==M_MOUTH) return commit;
    double sum=0;
    unsigned used=0;
    for(int j=0;j<h;++j){
        double top=0;
        int pick=-1;
        for(int t=0;t<T;++t){
            const double v=row(j)[t]*(used>>t&1?(mode==M_EYE?0:sharp):1);
            if(v>top){top=v; pick=t;}
        }
        if(pick<0) continue;
        sum+=top;
        used|=1u<<pick;
    }
    return mode==M_EYE?sum:std::max(sum,commit);
}

Level level(const EvalContext& c,int rule,int planet){
    Level lv;
    lv.plus1=c.hand_played_plus1;
    for(int t=0;t<T;++t){
        double &x=lv.chips[t],&m=lv.mult[t];
        x=c.hand_chips[t];
        m=c.hand_mult[t];
        if(planet==t||planet==T){x+=STEP_C[t]; m+=STEP_M[t];}
        if(rule&R_ARM){x=std::max(BASE_C[t],x-STEP_C[t]); m=std::max(BASE_M[t],m-STEP_M[t]);}
        if(rule&R_FLINT){x=std::floor(x*.5+.5); m=std::max(1.,std::floor(m*.5+.5));}
        lv.grow[t]=false;  // Obelisk grows only when another type has been played as often.
        for(int k=0;k<T;++k) lv.grow[t]|=k!=t&&lv.plus1[k]-1>=lv.plus1[t];
    }
    return lv;
}
void traits(const EvalContext& c,const int32_t* code,int skip,uint32_t& flags,uint64_t& wants){
    flags=0;
    wants=0;
    for(int j=0;j<c.n_jokers;++j){
        if(j==skip||(code[j]&C_DEAD)) continue;
        const int id=code[j]&C_ID;
        if(id&&id<F_SHARP) flags|=1u<<(id-1);
        if(id) wants|=bit(id);
    }
    flags&=SHAPE;
    wants&=WANTS|SUITS|bit(F_FIST);
    for(int j=0;j<c.n_jokers;++j)
        if(j!=skip&&!(code[j]&C_DEAD)&&int(c.jokers[j].op)==int(OP_BLACKBOARD)) wants|=BOARD;
}
int load(const EvalContext* deck,int chunks,CardInfo* cards){
    int n=0;
    for(int c=0;c<chunks;++c) for(int i=0;i<deck[c].n_cards;++i){
        if(n==256) return -1;
        cards[n++]=deck[c].cards[i];
    }
    return n;
}
}

extern "C" {
int sl_abi(){return sizeof(EvalContext);}
const char* sl_stamp(){return SL_STAMP;}  // Set by build.sh.

int sl_eval(const EvalContext* deck,int chunks,const EvalContext* lines,const int32_t* codes,
            const Job* jobs,int P,const double* tx,const Aim* aims,double blood,
            const uint8_t* picks,int K,int M,double* totals,double* single,double* types){
    CardInfo cards[256];
    const int N=load(deck,chunks,cards);
    if(N<1||M<1||M>MAX_M||M>N||K<1||K>MAX_K) return -2;
    std::vector<Group> groups;
    for(int p=0;p<P;++p){
        const Job& jb=jobs[p];
        const EvalContext& c=lines[jb.line];
        const int32_t* code=codes+MAX_J*jb.line;
        if(c.n_jokers>MAX_J||jb.hold<1||jb.seen<1||jb.seen>M||jb.aim<0||jb.aim>1) return -3;
        uint32_t flags;
        uint64_t wants;
        traits(c,code,jb.skip,flags,wants);
        const int rule=jb.rule&R_CARDS,which=wants&AIMED?jb.aim:0;
        const Aim* aim=aims+which*K;
        auto it=std::find_if(groups.begin(),groups.end(),[&](const Group& g){
            return g.flags==flags&&g.rule==rule&&g.n==jb.seen&&g.aim==which&&g.wants==wants;});
        if(it==groups.end()){
            groups.push_back(Group{flags,rule,jb.seen,which,wants,std::vector<Pool>(K)});
            it=groups.end()-1;
            for(int k=0;k<K;++k){
                CardInfo raw[MAX_M];
                for(int i=0;i<jb.seen;++i) raw[i]=cards[picks[k*M+i]];
                build(raw,jb.seen,flags,rule,wants,aim[k],blood,PER_TYPE,it->pools[k]);
            }
        }
        Level lv=level(c,jb.rule,jb.planet);
        lv.discards=jb.discards;
        const Shape sh(flags);
        const int h=std::clamp(int(jb.hands),1,MAX_H);
        // Joker order may change between hands, so every table entry takes its own best assignment.
        // Card Sharp copies act across hands and get separate tables.
        struct Table {int sharp; double tab[3][MAX_K*T];};
        std::vector<Table> tables;
        int map[3]={0,0,0};
        assignments(c,code,jb.skip,[&](const Line& l){
            if(tables.empty()){
                const bool later=l.n[F_SUMMIT],last=l.n[F_DUSK]||l.n[F_ACROBAT];
                map[1]=later?1:0;
                map[2]=last?2:map[1];
            }
            Table now{l.n[F_SHARP],{}};
            double mean=0;
            for(int s=0;s<3;++s) if(map[s]==s)
                fill_table(l,lv,jb,aim,blood,it->pools,STAGE[s]|(jb.discards<=0?1:0),tx+T*p,sh,now.tab[s]);
            for(int s=0;s<K;++s) mean+=blind(now.tab,map,K,s,h,jb.mode,ipow(3,now.sharp));
            auto old=std::find_if(tables.begin(),tables.end(),[&](const Table& x){return x.sharp==now.sharp;});
            if(old==tables.end()) tables.push_back(now);
            else for(int s=0;s<3;++s) if(map[s]==s)
                for(int i=0;i<K*T;++i) old->tab[s][i]=std::max(old->tab[s][i],now.tab[s][i]);
            return mean;
        });
        double best=-1;
        for(const Table& x:tables){
            double sum[MAX_K],mean=0;
            for(int s=0;s<K;++s) mean+=sum[s]=blind(x.tab,map,K,s,h,jb.mode,ipow(3,x.sharp));
            if(mean<=best) continue;
            best=mean;
            std::copy_n(sum,K,totals+p*K);
            const double* one=x.tab[map[h==1?2:0]];
            std::fill_n(types+p*T,T,0.);
            for(int k=0;k<K;++k){
                single[p*K+k]=*std::max_element(one+k*T,one+(k+1)*T);
                for(int t=0;t<T;++t) types[p*T+t]+=one[k*T+t]/K;
            }
        }
    }
    return 0;
}

// For every candidate: clear chance, mean log2 margin, score now. next is optional [C,M].
int sl_clear(const EvalContext* hand,const EvalContext* deck,int chunks,const int32_t* code,const Spot* spot,
             const double* tx,const Aim* aims,double blood,double need,const uint8_t* picks,int M,int Q,
             const uint8_t* fresh,int F,const uint32_t* subs,const uint8_t* plays,int C,double* out,double* next){
    CardInfo pile[256];
    const int N=load(deck,chunks,pile),n=hand->n_cards;
    if(N<0||n<1||M<1||M>MAX_K||Q<0||Q>N||n+Q>MAX_M||F<0||F>MAX_M||F>N) return -2;
    const Spot& sp=*spot;
    const bool five=sp.rule&R_PSYCHIC;
    const int rule=sp.rule&R_CARDS;
    uint32_t flags;
    uint64_t wants;
    traits(*hand,code,-1,flags,wants);
    const Shape sh(flags);
    Level lv=level(*hand,sp.rule,-1);
    lv.discards=sp.discards;
    Level late=lv;  // Later hands: about half the discards, and one more hand drawn.
    late.discards=.5*sp.discards;
    late.drawn=8;
    Job jb{};
    jb.rule=sp.rule;
    jb.hold=sp.size;
    std::vector<Pool> deals(F?M:0);
    for(size_t m=0;m<deals.size();++m){
        CardInfo raw[MAX_M];
        for(int i=0;i<F;++i) raw[i]=pile[fresh[m*F+i]];
        build(raw,F,flags,rule,wants,aims[m],blood,PER_TYPE,deals[m]);
    }
    Pool now;
    now.n=n;
    for(int i=0;i<n;++i){now.card[i]=cursed(hand->cards[i],rule,sh.pareidolia); now.id[i]=i;}
    Pool own;
    build(hand->cards,n,flags,rule,wants,aims[0],blood,PER_TYPE,own);
    const std::vector<Pool> mine{own};
    Line line;
    std::vector<Line> every;
    double top=-1,later[2][MAX_K*T]={};
    assignments(*hand,code,-1,[&](const Line& l){
        double tab[MAX_K*T]={},cur[T],v;
        fill_table(l,late,jb,aims,blood,deals,1,tx,sh,tab);
        fill_table(l,lv,jb,aims,blood,mine,0,tx,sh,cur);
        v=*std::max_element(cur,cur+T)*M;
        for(size_t m=0;m<deals.size();++m) v+=*std::max_element(tab+m*T,tab+(m+1)*T);
        if(v>top){top=v; line=l;}
        every.push_back(l);
        return v;
    });
    fill_table(line,late,jb,aims,blood,deals,1,tx,sh,later[0]);
    fill_table(line,late,jb,aims,blood,deals,3,tx,sh,later[1]);
    const double sharp=ipow(3,line.n[F_SHARP]);
    // fire() averages Loyalty Card at X1.5. Its countdown is public, so use the exact hand here.
    double loyal[MAX_H+1];
    for(int j=0;j<=MAX_H;++j)
        loyal[j]=sp.loyal<0?1:ipow((j-sp.loyal)%6==0&&j>=sp.loyal?4/1.5:1/1.5,line.n[F_LOYALTY]);
    unsigned played=0;
    for(int t=0;t<T;++t) played|=unsigned(hand->hand_played_this_round[t]!=0)<<t;

    std::vector<double> score(C),hit(C),gap(C);
    std::vector<int> type(C,-1);
    CardFx fn[MAX_M];
    const int stage_now=(sp.discards==0?1:0)|(sp.hands==1?2:0);
    const bool due=sp.loyal==0,known=sp.loyal>=0;
    for(const Line& l:every){
    for(int i=0;i<n;++i) fn[i]=effects(now.card[i],l.n,aims[0],blood,stage_now,l.lead_id);
    for(int c=0;c<C;++c) if(plays[c]){
        int32_t idx[5];
        int len=0;
        for(int i=0;i<n&&len<5;++i) if(subs[c]>>i&1) idx[len++]=i;
        Combo x;
        x.h=read_hand(now.card,idx,len,sh,sh.splash);
        for(int j=0;j<len;++j) if(x.h.mask>>j&1) x.idx[x.k++]=idx[j];
        dress(x,now.card,n,~subs[c],sh.pareidolia);
        x.exact=true;
        type[c]=x.h.ht;
        if(!len||(five&&len<5)||(sp.banned>>x.h.ht&1)) continue;
        const double repeat=played>>x.h.ht&1?ipow(3,l.n[F_SHARP]):1;
        const double turn=known?ipow(due?4/1.5:1/1.5,l.n[F_LOYALTY]):1;
        score[c]=std::max(score[c],value(now,fn,l,lv,x,n,five,stage_now,tx[x.h.ht],sh,len)*repeat*turn);
    }
    }

    static thread_local Pool u;
    static thread_local std::vector<Entry> list[2];
    const int st[2]={(sp.discards==0?1:0)|(sp.hands==2?2:0),(sp.discards<=1?1:0)|(sp.hands==1?2:0)};
    const bool same=st[0]==st[1]||!(line.n[F_DUSK]||line.n[F_ACROBAT]||line.n[F_SUMMIT]);
    for(int m=0;m<M;++m){
        CardInfo raw[MAX_M];
        std::copy_n(hand->cards,n,raw);
        for(int i=0;i<Q;++i) raw[n+i]=pile[picks[m*Q+i]];
        build(raw,n+Q,flags,rule,wants,aims[m],blood,EVERY,u);
        bool special=line.blackboard||line.n[F_FIST]||sh.splash||line.n[F_BARON]||line.n[F_MOON];
        for(int i=0;i<u.n;++i) special|=u.card[i].is_active_stone||u.card[i].is_steel;
        CardFx f[2][MAX_M];
        // Best way to play a scoring core from the available cards. x becomes that play.
        auto play=[&](Combo& x,unsigned avail,int hold,int w,unsigned& cards,double& factor){
            double best=0;
            const Combo core=x;
            auto attempt=[&](Combo y){
                if(special) dress(y,u.card,u.n,avail,sh.pareidolia);
                if(!y.k||y.k>hold) return;
                unsigned set=0;
                double m=0;
                const double v=value(u,f[w],line,lv,y,hold,five,st[w],tx[y.h.ht],sh,0,&set,&m);
                if(v>best){best=v; x=y; cards=set; factor=m;}
            };
            if(special) kickers(core,u.card,u.n,avail,u.keep,sh,wants,attempt);
            else attempt(core);
            return best;
        };
        for(int w=0;w<(same?1:2);++w){
            for(int i=0;i<u.n;++i) f[w][i]=effects(u.card[i],line.n,aims[m],blood,st[w],line.lead_id);
            list[w].clear();
            for(size_t q=0;q<u.combos.size();++q){
                Combo x=u.combos[q];
                Entry e{0,0,0,0,0,int(q)};
                for(int j=0;j<x.k;++j) e.core|=1u<<u.id[x.idx[j]];
                unsigned cards=0;
                e.top=play(x,~0u,sp.size,w,cards,e.factor);
                e.ht=x.h.ht;
                for(int j=0;j<x.k;++j) cards|=1u<<x.idx[j];
                for(int i=0;i<u.n;++i) if(cards>>i&1) e.uses|=1u<<u.id[i];
                list[w].push_back(e);
            }
            std::stable_sort(list[w].begin(),list[w].end(),[](const Entry& a,const Entry& b){return a.top>b.top;});
        }
        for(int c=0;c<C;++c){
            const int H=sp.hands-(plays[c]?1:0),w=same?0:plays[c]?0:1,k=__builtin_popcount(subs[c]);
            double total=score[c],v=0;
            if(H>0){
                const int draws=sp.draw?sp.draw:std::max(0,sp.size-(n-k));
                const int q=std::min(Q,draws+(plays[c]?sp.extra_play:sp.extra_drop));
                const int hold=std::max(1,n-k+std::min(draws,int(sp.left)));
                // Banner loses a discard, Blue Joker the cards just drawn.
                const double lost=(plays[c]?0:30*line.n[F_BANNER])+2*line.n[F_BLUE]*std::min(draws,int(sp.left));
                const unsigned gone=subs[c]|~((1u<<(n+q))-1);
                unsigned used=played,banned=unsigned(sp.banned),avail=0;
                int only=-1,pick=-1;
                auto spend=[&](int t){
                    used|=1u<<t;
                    if(sp.mode==M_EYE) banned|=1u<<t;
                    if(sp.mode==M_MOUTH) only=t;
                };
                auto legal=[&](int t){return !(banned>>t&1)&&(only<0||only==t);};
                if(plays[c]) spend(type[c]);
                if(special) for(int i=0;i<u.n;++i) if(!(gone>>u.id[i]&1)) avail|=1u<<i;
                for(const Entry& e:list[w]){
                    if(e.top*sharp<=v) break;
                    if(e.core&gone) continue;
                    double s=e.top,m=e.factor;
                    int ht=e.ht;
                    if(special&&((e.uses&gone)||hold<sp.size)){
                        Combo x=u.combos[e.combo];
                        unsigned cards=0;
                        s=play(x,avail,hold,w,cards,m);
                        ht=x.h.ht;
                    }
                    if(!legal(ht)) continue;
                    s=std::max(0.,s-lost*m);
                    s*=used>>ht&1?sharp:1;
                    if(s>v){v=s; pick=ht;}
                }
                const int turn=plays[c]?1:0;  // Hands played before this one.
                v*=loyal[std::min(turn,MAX_H)];
                total+=v;
                if(pick>=0) spend(pick);
                for(int j=1;j<H&&F;++j){
                    const double* row=later[j==H-1]+T*((m+j)%M);
                    double best=0;
                    int t1=-1;
                    for(int t=0;t<T;++t) if(legal(t)){
                        const double s=row[t]*(used>>t&1?sharp:1);
                        if(s>best){best=s; t1=t;}
                    }
                    total+=best*loyal[std::min(turn+j,MAX_H)];
                    if(t1>=0) spend(t1);
                }
            }
            hit[c]+=total>=need;
            gap[c]+=std::log2(std::max(total,1.)/need);
            if(next) next[c*M+m]=v;
        }
    }
    for(int c=0;c<C;++c){
        out[3*c]=score[c]>=need?1:hit[c]/M;
        out[3*c+1]=gap[c]/M;
        out[3*c+2]=score[c];
    }
    return 0;
}
}
