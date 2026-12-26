// Only public positional inputs. Caller owns all arrays. No RNG, no mutable game.
#include <algorithm>
#include <vector>
#include "fast_score_core.hpp"

namespace {
constexpr int D=80, H=12;
inline int pc(unsigned m){return __builtin_popcount(m);}
inline double choose(int n,int k){
    if(k<0 || k>n) return 0;
    double v=1;
    for(int i=1;i<=k;++i) v=v*(n-k+i)/i;
    return v;
}
inline void close_max(float *a,int size){
    for(int s=1;s<size;s*=2)
        for(int b=0;b<size;b+=2*s)
            for(int i=0;i<s;++i) a[b+s+i]=std::max(a[b+s+i],a[b+i]);
}
enum Attr {Steel,Glass,Red,Blue,Gold,Purple,Face,King,Debuff,Hidden,Black,
           OFace,Two,Six,Enh,OBlue,OGold,OPurple,Castle,Mail,Idol,Ancient,Jack,GoldSeal};
enum Flag {First,FirstD,Room,Disc,Ox,Arm,Tooth,Hook,Psychic,Eye,Mouth,Serpent};
enum Joker {Green,Square,Trousers,Ride,Obelisk,Runner,Wee,Vampire,Space,Nova,DNA,Sixth,
            Burnt,Trading,JCastle,JMail,JIdol,JAncient,Road,Faceless};
}
extern "C" {
int fcv_abi(){return sizeof(EvalContext);}
void fcv_windows(int mode,const uint16_t *p,int n){
    if(mode<0 || mode>=4 || n<0 || n>MAX_STRAIGHT_WINS) return;
    std::copy_n(p,n,g_straight_wins[mode]);
    g_straight_win_counts[mode]=n;
}
// Rows in combinations order. Classify once even for a dozen joker orders.
int fcv_score(const EvalContext* ctx,int P,int cap,uint16_t* masks,uint16_t* cls,double* scores){
    int n=ctx->n_cards, row=0;
    if(n<1 || n>16 || P<1) return -1;
    for(int k=1;k<=std::min(n,5);++k){
        int32_t sub[]={0,1,2,3,4};
        for(;;){
            if(row>=cap) return -1;
            auto c=classify_subset(ctx[0],sub,k);
            int bits=0,sc=0;
            for(int j=0;j<k;++j){
                bits|=1<<sub[j];
                if(c.mask&(1<<j)) sc|=1<<sub[j];
            }
            masks[row]=bits;
            cls[2*row]=c.ht; cls[2*row+1]=sc;
            for(int p=0;p<P;++p){
                double* dst=scores+2*(row*P+p);
                score_classified(ctx[p],sub,k,c,dst[0],dst[1]);
            }
            ++row;
            int i=k-1;
            while(i>=0 && sub[i]==n-k+i) --i;
            if(i<0) break;
            ++sub[i];
            for(int j=i+1;j<k;++j) sub[j]=sub[j-1]+1;
        }
    }
    return row;
}

// Metadata order is shared with native.py. Non-legal Bell subsets participate
// in the remaining-hand DP but never get action rows.
int fcv_emit(const EvalContext* ctx,const int32_t* meta,const uint16_t* attr,
             const float* val,double needed,int N,const uint16_t* masks,const uint16_t* cls,
             const double* scores,const uint8_t* cert,const uint8_t* swaps,float* out,int cap){
    const int n=ctx->n_cards, size=1<<n, all=size-1;
    const int hands=meta[0], forced=meta[1], todo=meta[2], most=meta[3],
              pool=meta[4], deck=meta[5], extra=meta[6], flags=meta[7], jk=meta[8];
    auto flag=[&](int x){return bool(flags&(1<<x));};
    auto has=[&](int x){return bool(jk&(1<<x));};
    const int *played=meta+9, *suits=played+H, *ranks=suits+4;
    const int high=*std::max_element(played,played+H);
    int K=(flag(Eye)||flag(Mouth))?H:1;
    thread_local std::vector<float> dp;
    dp.assign(size*K,-INFINITY);
    for(int t=0;t<K;t++) dp[t*size]=0;
    int top=-1, count=0; bool any=false;
    for(int i=0;i<N;i++){
        int m=masks[i];
        dp[(K==1?0:cls[2*i]*size)+m]=scores[2*i];
        if((m&forced)!=forced) continue;
        count++;
        any|=bool(cert[i]);
        if(top<0 || scores[2*i]>scores[2*top] ||
          (scores[2*i]==scores[2*top] && scores[2*i+1]>scores[2*top+1])) top=i;
    }
    int total=count*(1+flag(Disc));
    if(total>cap || !count) return -total;
    for(int t=0;t<K;++t) close_max(dp.data()+t*size,size);
    const double best=scores[2*top];
    std::fill_n(out,total*D,0.f);
    unsigned suit_mask[4]={}, vis=0;
    double value=0;
    for(int i=0;i<n;++i){
        value+=val[i];
        auto &c=ctx->cards[i];
        if(c.face_down||c.is_active_stone) continue;
        vis|=1<<i;
        for(int u=0;u<4;u++) if(c.suit_mask&(1<<u)) suit_mask[u]|=1<<i;
    }
    double flush[6][4][6]; int draws[6];
    for(int k=1;k<=5;++k){
        int d=draws[k]=std::clamp(flag(Serpent)?3:k+extra,0,std::min(deck,pool));
        double den=choose(pool,d);
        for(int u=0;u<4;++u){
            double below=0;
            for(int r=0;r<=5;r++){
                flush[k][u][r]=std::max(0.,1-below);
                below+=choose(suits[u],r)*choose(pool-suits[u],d-r)/den;
            }
        }
    }
    int row=0;
    for(int i=0;i<N;++i){
        int m=masks[i], ht=cls[2*i], sc=cls[2*i+1], bit=1<<ht;
        if((m&forced)!=forced) continue;
        const int keep=all^m,k=pc(m), rem=n-k;
        auto cnt=[&](int a,int b){return pc(attr[a]&b);};
        const bool hidden=m&attr[Hidden],room=flag(Room);
        double e=scores[2*i],c=scores[2*i+1];
        for(int disc=0;disc<=flag(Disc);disc++){
            float *f=out+(row+disc*count)*D;
            bool play=!disc, bad=play&&!hidden&&((ctx->banned_hand_mask&bit)||(flag(Psychic)&&k!=5));
            bool ok=play&&!bad&&!hidden;
            auto on=[&](int j){return ok&&has(j);};
            f[1]=k/5.f; f[9]=std::min(1.5,cnt(Steel,keep)/4.); f[20]=any;
            if(play){
                f[0]=1; f[2]=std::min(1.5,std::log1p(e)/15); f[3]=e/std::max(1.,best);
                f[4]=std::min(2.,e/needed); f[5]=std::min(2.,c/needed); f[6]=cert[i];
                f[7]=std::min(3.,e*hands/needed); f[8]=top==i;
                f[10]=cnt(Glass,m)/4.; f[11]=std::min(1.5,cnt(Red,m)/3.);
                f[12]=std::min(1.5,cnt(Blue,keep)/2.); f[13]=std::min(1.5,cnt(Gold,keep)/3.);
                f[14]=rem && cnt(Black,keep)==rem; f[15]=k==4&&has(Square);
                f[16]=cnt(Face,m)/5.; f[17]=std::min(1.5,cnt(King,keep)/4.);
                f[18]=cnt(Debuff,m)/5.; f[19]=cnt(Hidden,m)/5.; f[21]=any&&!cert[i];
                f[26]=swaps[i]/10.;
            } else {
                double dv=0;
                for(int x=m;x;x&=x-1) dv+=val[__builtin_ctz(x)];
                f[22]=1; f[4]=std::min(2.,best/needed); f[10]=std::min(1.5,cnt(Glass,keep)/4.);
                f[12]=std::min(1.5,cnt(Purple,m)/2.);
                f[25]=std::clamp((value-dv)/(2*std::max(1,rem)),0.,1.5);
                f[26]=std::min(1.5,dv/(2*k));
                int sf=(ctx->joker_flags&JF_FOUR_FINGERS)?4:5;
                double pf=0;
                for(int u=0;u<4;++u) pf=std::max(pf,flush[k][u][std::max(0,sf-pc(suit_mask[u]&keep))]);
                f[75]=pf;
                int rankset=0,M=0;
                for(int x=keep&vis;x;x&=x-1){
                    int rank=ctx->cards[__builtin_ctz(x)].rank;
                    if(rank>=0) rankset|=1<<rank;
                }
                for(int x=rankset;x;x&=x-1) M+=ranks[__builtin_ctz(x)];
                f[76]=1.-choose(pool-M,draws[k])/choose(pool,draws[k]);
            }
            bool face=sc&attr[OFace];
            f[32]=hidden?0:(ht+1)/12.; f[33]=bad; f[34]=flag(First); f[35]=flag(FirstD);
            f[36]=on(Green); f[37]=on(Square)&&k==4; f[38]=on(Trousers)&&(ht==2||ht==6||ht==10);
            f[39]=on(Ride)&&face; f[40]=on(Ride)&&!face;
            f[41]=on(Obelisk)&&played[ht]==high; f[42]=on(Obelisk)&&played[ht]<high;
            f[43]=on(Runner)&&(ht==4||ht==8); f[44]=on(Wee)&&(sc&attr[Two]);
            f[45]=on(Vampire)&&(sc&attr[Enh]); f[46]=on(Space); f[47]=on(Nova)?(played[ht]+1)/20.:0;
            f[48]=on(DNA)&&flag(First)&&k==1;
            f[49]=on(Sixth)&&flag(First)&&k==1&&(m&attr[Six])&&room;
            f[50]=disc&&flag(FirstD)&&has(Burnt); f[51]=disc&&flag(FirstD)&&has(Trading)&&k==1;
            f[52]=disc&&has(JCastle)?cnt(Castle,m):0; f[53]=disc&&has(JMail)?cnt(Mail,m):0;
            f[54]=disc&&room?cnt(OPurple,m):0; f[55]=room?cnt(OBlue,keep):0; f[56]=cnt(OGold,keep);
            f[57]=disc&&has(Green); f[58]=ok&&flag(Ox)&&ht==most; f[59]=ok&&flag(Arm);
            f[60]=play&&flag(Tooth); f[61]=hidden; f[62]=ok&&(todo&bit); f[63]=room;
            f[64]=on(JIdol)?cnt(Idol,sc):0; f[65]=on(JAncient)?cnt(Ancient,sc):0;
            f[66]=!hidden&&played[ht]==high;
            int j=67;
            for(int x=m;x;x&=x-1) f[j++]=(__builtin_ctz(x)+1.)/n;
            bool last=play&&hands==1;
            bool unknown=!last&&((play&&flag(Hook))||(flag(Psychic)&&rem<5)||(play&&K>1&&hidden));
            double rest=0;
            if(!last&&!unknown) for(int t=0;t<K;t++){
                if(play&&((flag(Eye)&&t==ht)||(flag(Mouth)&&t!=ht))) continue;
                rest=std::max(rest,double(dp[t*size+keep]));
            }
            f[72]=std::min(1.5,std::log1p(rest)/15); f[73]=std::min(2.,((play?e:0)+rest)/needed);
            f[74]=unknown;
            f[77]=disc&&has(Road)?cnt(Jack,m):0; f[78]=disc&&has(Faceless)&&cnt(OFace,m)>=3;
            f[79]=ok?cnt(GoldSeal,sc):0;
        }
        ++row;
    }
    return total;
}
}
