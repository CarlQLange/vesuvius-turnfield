// agg.cpp in a fifth of the memory: the same average linkage, the same rule that a face passes any place round the roll only once.
// Lists are chained through the patches and edges themselves, and the two tables hold only numbers, since each entry's key can be worked out from what it points to.
#include <cstdint>
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>
typedef int64_t I; typedef uint64_t U;
static inline U mix(U x){ x^=x>>31; x*=0x7fb5d329728ea185ull; x^=x>>27; x*=0x81dadef4bc2dd44dull; return x^(x>>33); }
struct Table{ std::vector<int> v; U m; I used=0;      // -1 free, -2 emptied
  Table(I n){ U s=16; while(s*6<(U)n*10) s<<=1; v.assign(s,-1); m=s-1; }
  void put(U h,int x){ U i=h&m; while(v[i]>=0) i=(i+1)&m; used+=v[i]==-1; v[i]=x; }
  void drop(U h,int x){ for(U i=h&m;v[i]!=-1;i=(i+1)&m) if(v[i]==x){ v[i]=-2; return; } }
  template<class F> int find(U h,F same){ for(U i=h&m;v[i]!=-1;i=(i+1)&m) if(v[i]>=0&&same(v[i])) return v[i]; return -1; }
  bool full(){ return (U)used*10>m*8; }
  template<class F> void rebuild(F hash){ std::vector<int> a; a.reserve(m/2); for(int x:v) if(x>=0) a.push_back(x); std::fill(v.begin(),v.end(),-1); used=0; for(int x:a) put(hash(x),x); } };
struct Q{ float p; int e; float s,l; bool operator<(const Q&o)const{return p<o.p;} };
extern "C" I agg(I n,I ne,int*ei,int*ej,float*es,float*el,const float*pos,const float*nor,const float*ang,const int*zc,
  double thr,double L0,double tol,double slack,double frac,int once,I NT,I ZC,int*root,int*off,int strict){
  // ei, ej, es, el are used up. strict=0 is agg.cpp as it stands: a border that has been folded into a longer one can still be used at its old, shorter strength. strict=1 forgets it, which is average linkage proper
  const I T0=60; int*r=root,*o=off; std::vector<int> tb(n),next(n,-1),last(n),size(n,1),half(ne*2,-1),head(n,-1),tail(n,-1); std::vector<char> no(ne,0),gone(ne,0); std::priority_queue<Q> H; I refused=0; Table EH(ne),CH(once?n:1);
  auto eh=[&](U a,U b){ if(a>b) std::swap(a,b); return mix((a<<32)|b); }; auto ch=[&](U a,I t,int m){ return mix((a<<36)|(U)(((t+T0)*NT+tb[m])*ZC+zc[m])); };
  auto chain=[&](int a,int h){ half[h]=-1; if(head[a]<0) head[a]=h; else half[tail[a]]=h; tail[a]=h; };
  auto push=[&](int e){ if(es[e]>thr*el[e]) H.push({(float)(es[e]/(el[e]+L0)),e,es[e],el[e]}); };
  for(I i=0;i<n;i++){ r[i]=last[i]=i; o[i]=0; tb[i]=std::min<I>(NT-1,std::max<I>(0,(I)std::floor((ang[i]+.5)*NT))); if(once) CH.put(ch(i,0,i),i); }
  for(I e=0;e<ne;e++){ EH.put(eh(ei[e],ej[e]),e); chain(ei[e],2*e); chain(ej[e],2*e+1); push(e); }
  while(!H.empty()){ Q q=H.top(); H.pop(); int e0=q.e; if((strict&&gone[e0])||no[e0]||es[e0]!=q.s||el[e0]!=q.l) continue; int i=ei[e0],j=ej[e0],a=r[i],b=r[j]; if(a==b) continue;
    if(size[b]>size[a]){ std::swap(a,b); std::swap(i,j); }
    float d=ang[j]-ang[i]; int w=d>.5?-1:(d<-.5?1:0); I sh=o[i]+w-o[j];
    if(once){ double lim=slack+frac*size[b],bad=0; for(int m=b;m>=0;m=next[m]){ I t=o[m]+sh; if(std::llabs(t)>=T0-1){bad=1e18;break;}
        int p=CH.find(ch(a,t,m),[&](int p){ return r[p]==a&&o[p]==t&&tb[p]==tb[m]&&zc[p]==zc[m]; }); if(p>=0){ double g=0; for(int k=0;k<3;k++) g+=(pos[3*m+k]-pos[3*p+k])*(nor[3*m+k]+nor[3*p+k])*.5; if(std::fabs(g)>tol&&++bad>lim) break; } }
      if(bad>lim){ no[e0]=1; refused++; continue; } }
    for(int m=b;m>=0;m=next[m]){ I t=o[m]+sh; if(once) CH.drop(ch(b,o[m],m),m); r[m]=a; o[m]=t; if(once&&CH.find(ch(a,t,m),[&](int p){ return p!=m&&r[p]==a&&o[p]==t&&tb[p]==tb[m]&&zc[p]==zc[m]; })<0) CH.put(ch(a,t,m),m); }
    if(once&&CH.full()) CH.rebuild([&](int p){ return ch(r[p],o[p],p); });
    next[last[a]]=b; last[a]=last[b]; size[a]+=size[b]; int h=head[b]; head[b]=tail[b]=-1;
    while(h>=0){ int k=h,e=h>>1; h=half[h]; if(gone[e]) continue; int x=r[ei[e]],y=r[ej[e]]; if(x==y){ gone[e]=1; EH.drop(eh(a,b),e); continue; } int c=x==a?y:x;
      EH.drop(eh(b,c),e); int f=EH.find(eh(a,c),[&](int f){ int x=r[ei[f]],y=r[ej[f]]; return (x==a&&y==c)||(x==c&&y==a); });
      if(f>=0){ if(el[e]>el[f]){ ei[f]=ei[e]; ej[f]=ej[e]; } es[f]+=es[e]; el[f]+=el[e]; no[f]|=no[e]; gone[e]=1; }
      else { f=e; EH.put(eh(a,c),e); chain(a,k); }
      if(!no[f]) push(f); }
    if(EH.full()) EH.rebuild([&](int e){ return eh(r[ei[e]],r[ej[e]]); }); }
  return refused; }
