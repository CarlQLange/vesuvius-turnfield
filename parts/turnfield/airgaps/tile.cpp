// Faces, one tile at a time. Same steps and settings as faces.py: papyrus mask, boundary facets, normals smoothed over the surface,
// the cut and the neck, and the pieces (patches) of surface inside cubes of 8 voxels. A tile is a core and a margin; only the core is reported.
// A facet's key is its place in the whole box, ((z*Y+y)*X+x)*6+side; a patch is known by its lowest facet key, so tiles agree on names.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <unordered_map>
typedef int64_t I; typedef uint64_t U; typedef uint8_t B;
static const int TAN[6][4]={{2,3,4,5},{2,3,4,5},{0,1,4,5},{0,1,4,5},{0,1,2,3},{0,1,2,3}};
static const int CELL=8,DS=4;

static std::vector<float> gauss(double s,double cut){ int r=int(cut*s+.5); std::vector<float> w(r+1); double t=0; for(int k=-r;k<=r;k++) t+=std::exp(-.5*k*k/(s*s)); for(int k=0;k<=r;k++) w[k]=std::exp(-.5*k*k/(s*s))/t; return w; }
static inline I mirror(I i,I n){ while(i<0||i>=n) i=i<0?-1-i:2*n-1-i; return i; }
// blur in place along z, y and x, mirrored at the ends
static void blur(float*a,I Z,I Y,I X,const std::vector<float>&w){
  int r=w.size()-1; std::vector<float> buf(std::max(Z,Y)*X); std::vector<float> row(X+2*r); const float w0=w[0];
  auto lines=[&](I n,I stride,float*p){ for(I i=0;i<n;i++){ float*o=&buf[i*X]; const float*c=p+i*stride; for(I x=0;x<X;x++) o[x]=w0*c[x];
      for(int k=1;k<=r;k++){ const float*l=p+mirror(i-k,n)*stride,*h=p+mirror(i+k,n)*stride; const float q=w[k]; for(I x=0;x<X;x++) o[x]+=q*(l[x]+h[x]); } }
    for(I i=0;i<n;i++) memcpy(p+i*stride,&buf[i*X],X*4); };
  for(I y=0;y<Y;y++) lines(Z,Y*X,a+y*X);
  for(I z=0;z<Z;z++) lines(Y,X,a+z*Y*X);
  for(I i=0;i<Z*Y;i++){ float*p=a+i*X; for(I x=-r;x<X+r;x++) row[x+r]=p[mirror(x,X)]; const float*c=&row[r]; for(I x=0;x<X;x++) p[x]=w0*c[x]; for(int k=1;k<=r;k++){ const float q=w[k]; for(I x=0;x<X;x++) p[x]+=q*(c[x-k]+c[x+k]); } } }

// across-the-sheets direction from the coarse grey s (Z,Y,X); reported for the window lo..lo+n, pointing out from the axis
static void across(float*s,I Z,I Y,I X,const I*lo,const I*n,const double*cy,const double*cx,std::vector<float>&N){
  blur(s,Z,Y,X,gauss(.7,4)); I V=Z*Y*X; std::vector<float> g[3],T[6]; const I st[3]={Y*X,X,1},sz[3]={Z,Y,X};
  for(int a=0;a<3;a++){ g[a].resize(V); I i=0; for(I z=0;z<Z;z++) for(I y=0;y<Y;y++) for(I x=0;x<X;x++,i++){ I p=a==0?z:a==1?y:x; I u=p+1<sz[a]?st[a]:0,d=p>0?st[a]:0; g[a][i]=u||d?(s[i+u]-s[i-d])*(u&&d?.5f:1.f):0; } }
  static const int ii[6]={0,1,2,0,0,1},jj[6]={0,1,2,1,2,2}; auto w=gauss(4,4);
  for(int q=0;q<6;q++){ T[q].resize(V); for(I i=0;i<V;i++) T[q][i]=g[ii[q]][i]*g[jj[q]][i]; blur(T[q].data(),Z,Y,X,w); }
  N.resize(n[0]*n[1]*n[2]*3);
  for(I z=0;z<n[0];z++) for(I y=0;y<n[1];y++){ I o=((z+lo[0])*Y+y+lo[1])*X+lo[2]; float*out=&N[(z*n[1]+y)*n[2]*3];
    #pragma omp simd
    for(I x=0;x<n[2];x++){ double a=T[0][o+x],b=T[1][o+x],c=T[2][o+x],d=T[3][o+x],e=T[4][o+x],f=T[5][o+x];
      double m=(a+b+c)/3,A=a-m,Bb=b-m,C=c-m,p=std::sqrt((A*A+Bb*Bb+C*C+2*(d*d+e*e+f*f))/6)+1e-30,det=(A*(Bb*C-f*f)-d*(d*C-f*e)+e*(d*f-Bb*e))/(2*p*p*p); det=std::min(1.,std::max(-1.,det));
      double h=std::acos(det)/3,l1=2*p*std::cos(h),l3=2*p*std::cos(h+2.0943951023931953),l2=-l1-l3;
      // columns of (M-l2)(M-l3), all along the first direction
      double a2=A-l2,b2=Bb-l2,c2=C-l2,a3=A-l3,b3=Bb-l3,c3=C-l3;
      double x0=a2*a3+d*d+e*e,x1=d*a3+b2*d+f*e,x2=e*a3+f*d+c2*e, y0=a2*d+d*b3+e*f,y1=d*d+b2*b3+f*f,y2=e*d+f*b3+c2*f, z0=a2*e+d*f+e*c3,z1=d*e+b2*f+f*c3,z2=e*e+f*f+c2*c3;
      double nx=x0*x0+x1*x1+x2*x2,ny=y0*y0+y1*y1+y2*y2,nz=z0*z0+z1*z1+z2*z2; bool u=nx>=ny&&nx>=nz,v=!u&&ny>=nz; double q0=u?x0:v?y0:z0,q1=u?x1:v?y1:z1,q2=u?x2:v?y2:z2,l=1/std::sqrt(q0*q0+q1*q1+q2*q2+1e-300);
      double t=q1*((y+lo[1]+.5)*DS-cy[z])+q2*((x+lo[2]+.5)*DS-cx[z]); l=t<0?-l:l; out[3*x]=q0*l; out[3*x+1]=q1*l; out[3*x+2]=q2*l; } } }

struct Tile{ I n=0; std::vector<float> f,N; std::vector<B> P; std::vector<int> first,vox,nb[4],root,L,cell,Q; std::vector<uint32_t> A,A2; std::vector<B> d,D; std::vector<int8_t> s; std::vector<float> c; std::vector<U> key;
  std::vector<int> pr; std::vector<U> pk; };      // per patch: its lowest facet here, and its name
static thread_local Tile K;
struct Patch{ U key; I n,z,y,x,a,b,c,s; }; struct Edge{ U a,b; I n; };
struct Facet{ int z,y,x; int8_t d,n[3]; float c; int face,turn; U patch; };
// patch a looks at patch b: rays; summed over them: length, length inside papyrus, grey above air along that, air gaps under and over two voxels wide that were crossed
struct Look{ U a,b; int n,kind,turn; float far,inside,grey,narrow,wide; };
struct Out{ std::vector<Patch> p; std::vector<Edge> e; std::vector<Look> k; std::vector<Facet> f; I facets=0; };

// v: grey of the tile (Z,Y,X) starting at lo of the box; core c0..c1 in box voxels; s: coarse grey (cz,cy,cx) starting at clo
static void build(const B*v,const I*sh,const I*lo,const I*box,const double*set,float*s,const I*csh,const I*clo,const I*cbox,const double*ay,const double*ax){
  const I Z=sh[0],Y=sh[1],X=sh[2],V=Z*Y*X; double air=set[0],pap=set[1],thr=set[2],sig=set[3],cut=set[4]; int rounds=(int)set[5],neck=(int)set[6]; Tile&t=K;
  float lut[256]; for(int i=0;i<256;i++) lut[i]=std::min(1.,std::max(0.,(i-air)/(pap-air))); t.f.resize(V); for(I i=0;i<V;i++) t.f[i]=lut[v[i]]; blur(t.f.data(),Z,Y,X,gauss(sig,3));
  const I PY=Y+2,PX=X+2,PV=(Z+2)*PY*PX; const I step[6]={-PY*PX,PY*PX,-PX,PX,-1,1}; t.P.assign(PV,128); t.first.resize(PV);
  for(I z=0;z<Z;z++) for(I y=0;y<Y;y++){ B*p=&t.P[((z+1)*PY+y+1)*PX+1]; const float*f=&t.f[(z*Y+y)*X]; const float h=thr; for(I x=0;x<X;x++) p[x]=f[x]>=h?64:0; }
  I n=0; for(I z=0;z<Z;z++) for(I y=0;y<Y;y++){ I o=((z+1)*PY+y+1)*PX+1; B*p=&t.P[o]; int*fi=&t.first[o]; const B*q[6]; for(int d=0;d<6;d++) q[d]=p+step[d];
      B m[4096]; for(I x=0;x<X;x++) m[x]=p[x]?((q[0][x]>>6)?0:1)|((q[1][x]>>6)?0:2)|((q[2][x]>>6)?0:4)|((q[3][x]>>6)?0:8)|((q[4][x]>>6)?0:16)|((q[5][x]>>6)?0:32):0;
      for(I x=0;x<X;x++){ fi[x]=n; p[x]|=m[x]; n+=__builtin_popcount(m[x]); } }
  t.n=n; t.vox.resize(n); t.d.resize(n); t.A.resize(n+1); t.A2.resize(n+1); for(auto&a:t.nb) a.resize(n);
  { static const uint32_t ax0[6]={0x000081,0x00007f,0x008100,0x007f00,0x810000,0x7f0000}; I i=0; for(I z=0;z<Z;z++) for(I y=0;y<Y;y++){ I o=((z+1)*PY+y+1)*PX+1; for(I x=0;x<X;x++) for(int m=t.P[o+x]&63;m;m&=m-1){ int d=__builtin_ctz(m); t.vox[i]=o+x; t.d[i]=d; t.A[i]=ax0[d]; i++; } } }
  const B*P=t.P.data(); const int*first=t.first.data(); auto at=[&](I o,int d){ return first[o]+__builtin_popcount(P[o]&((1<<d)-1)); };
  for(I i=0;i<n;i++){ I o=t.vox[i]; int d=t.d[i]; for(int j=0;j<4;j++){ int e=TAN[d][j]; I a=o+step[e]; B q=P[a]; t.nb[j][i]= q&128 ? n : !(q&64) ? at(o,e) : (P[a+step[d]]&64) ? at(a+step[d],e^1) : at(a,d); } }
  const int*n0=t.nb[0].data(),*n1=t.nb[1].data(),*n2=t.nb[2].data(),*n3=t.nb[3].data();
  for(int r=0;r<rounds;r++){ uint32_t*A=t.A.data(),*O=t.A2.data(); A[n]=0; auto X0=[](uint32_t w){ return (int)(w<<24)>>24; }; auto X1=[](uint32_t w){ return (int)(w<<16)>>24; }; auto X2=[](uint32_t w){ return (int)(w<<8)>>24; };
    #pragma omp simd
    for(I i=0;i<n;i++){ uint32_t w=A[i],a=A[n0[i]],b=A[n1[i]],c=A[n2[i]],d=A[n3[i]]; float x=X0(w)+X0(a)+X0(b)+X0(c)+X0(d),y=X1(w)+X1(a)+X1(b)+X1(c)+X1(d),z=X2(w)+X2(a)+X2(b)+X2(c)+X2(d);
      float l=127.f/(std::sqrt(x*x+y*y+z*z)+1e-6f); int p=(int)std::nearbyint(x*l),q=(int)std::nearbyint(y*l),k=(int)std::nearbyint(z*l); O[i]=(p&255)|((q&255)<<8)|((uint32_t)(k&255)<<16); }
    t.A.swap(t.A2); }
  I wl[3],wn[3]; for(int a=0;a<3;a++){ I g=std::min(lo[a]/DS,cbox[a]-1),h=std::min((lo[a]+sh[a]-1)/DS,cbox[a]-1); wl[a]=g-clo[a]; wn[a]=h-g+1; }
  std::vector<double> qy(wn[0]),qx(wn[0]); I olo[3]={wl[0],wl[1],wl[2]}; for(I z=0;z<wn[0];z++){ qy[z]=ay[z]-clo[1]*DS; qx[z]=ax[z]-clo[2]*DS; } across(s,csh[0],csh[1],csh[2],olo,wn,qy.data(),qx.data(),t.N);
  t.c.resize(n); t.s.resize(n+1); t.cell.resize(n); const float ct=cut; const I CY=box[1]/CELL+2,CX=box[2]/CELL+2;
  for(I i=0;i<n;i++){ I o=t.vox[i],z=o/(PY*PX)-1+lo[0],y=o/PX%PY-1+lo[1],x=o%PX-1+lo[2]; I a=std::min(z/DS,cbox[0]-1)-clo[0]-wl[0],b=std::min(y/DS,cbox[1]-1)-clo[1]-wl[1],e=std::min(x/DS,cbox[2]-1)-clo[2]-wl[2]; const float*N=&t.N[((a*wn[1]+b)*wn[2]+e)*3]; uint32_t w=t.A[i];
    float c=((int8_t)w*N[0]+(int8_t)(w>>8)*N[1]+(int8_t)(w>>16)*N[2])/127; t.c[i]=c; t.s[i]=c>=ct?1:c<=-ct?-1:0; t.cell[i]=(z/CELL*CY+y/CELL)*CX+x/CELL; }
  // steps over the surface to the nearest cut
  t.D.assign(n+1,neck+1); auto&Q=t.Q; Q.clear(); for(I i=0;i<n;i++){ int s=t.s[i]; if(!s){ t.D[i]=0; continue; } for(int j=0;j<4;j++){ int m=t.nb[j][i]; if(m<n&&t.s[m]!=s){ t.D[i]=1; Q.push_back(i); break; } } }
  for(size_t h=0;h<Q.size();h++){ int i=Q[h],k=t.D[i]; if(k>=neck) break; for(int j=0;j<4;j++){ int m=t.nb[j][i]; if(m<n&&t.D[m]>k+1){ t.D[m]=k+1; Q.push_back(m); } } }
  auto&R=t.root; R.resize(n); for(I i=0;i<n;i++) R[i]=i; auto root=[&](int i){ while(R[i]!=i){ R[i]=R[R[i]]; i=R[i]; } return i; };
  for(I i=0;i<n;i++) if(t.D[i]>neck) for(int j=0;j<4;j++){ int m=t.nb[j][i]; if(m<n&&m>i&&t.D[m]>neck&&t.cell[m]==t.cell[i]){ int a=root(i),b=root(m); if(a<b) R[b]=a; else R[a]=b; } }
  t.L.assign(n+1,0); for(I i=0;i<n;i++) if(t.D[i]>neck){ R[i]=root(i); t.L[R[i]]++; }
  t.pr.clear(); t.pk.clear(); std::vector<int>&L=t.L; for(I i=0;i<n;i++) if(t.D[i]>neck&&R[i]==i&&L[i]>=4){ I o=t.vox[i]; U z=o/(PY*PX)-1+lo[0],y=o/PX%PY-1+lo[1],x=o%PX-1+lo[2]; L[i]=t.pr.size(); t.pr.push_back(i); t.pk.push_back(((z*box[1]+y)*box[2]+x)*6+t.d[i]); } else if(R[i]==i) L[i]=-1;
  for(I i=0;i<n;i++) if(t.D[i]>neck){ if(R[i]!=i) L[i]=L[R[i]]; } else L[i]=-1; L[n]=-1; }

struct Loc{ I Y,X; const I*lo,*c0,*c1; Loc(const I*sh,const I*l,const I*a,const I*b):Y(sh[1]+2),X(sh[2]+2),lo(l),c0(a),c1(b){}
  bool at(I o,I*q)const{ q[0]=o/(Y*X)-1+lo[0]; q[1]=o/X%Y-1+lo[1]; q[2]=o%X-1+lo[2]; return q[0]>=c0[0]&&q[0]<c1[0]&&q[1]>=c0[1]&&q[1]<c1[1]&&q[2]>=c0[2]&&q[2]<c1[2]; } };
#define ARGS const B*v,const I*sh,const I*lo,const I*box,const double*set,float*s,const I*csh,const I*clo,const I*cbox,const double*ay,const double*ax,const I*c0,const I*c1
// pass 1: the patches of the core and how much border they share
extern "C" Out* patches(ARGS){
  build(v,sh,lo,box,set,s,csh,clo,cbox,ay,ax); Tile&t=K; Out*o=new Out; Loc W(sh,lo,c0,c1); I n=t.n,q[3]; std::vector<int> id(t.pr.size(),-1); std::vector<U> e;
  for(size_t k=0;k<t.pr.size();k++) if(W.at(t.vox[t.pr[k]],q)){ id[k]=o->p.size(); o->p.push_back({t.pk[k],0,0,0,0,0,0,0,0}); }
  for(I i=0;i<n;i++){ bool in=W.at(t.vox[i],q); o->facets+=in; int l=t.L[i]; if(l<0||id[l]<0) continue; Patch&p=o->p[id[l]]; uint32_t w=t.A[i]; p.n++; p.z+=q[0]; p.y+=q[1]; p.x+=q[2]; p.a+=(int8_t)w; p.b+=(int8_t)(w>>8); p.c+=(int8_t)(w>>16); p.s+=t.s[i];
    for(int j=0;j<4;j++){ int m=t.nb[j][i]; if(m>i&&t.L[m]>=0&&t.L[m]!=l) e.push_back((U)std::min(l,t.L[m])<<32|(U)std::max(l,t.L[m])); } }
  std::sort(e.begin(),e.end()); for(size_t a=0;a<e.size();){ size_t b=a; while(b<e.size()&&e[b]==e[a]) b++; U x=t.pk[e[a]>>32],y=t.pk[(uint32_t)e[a]]; o->e.push_back({std::min(x,y),std::max(x,y),(I)(b-a)}); a=b; }
  return o; }
// From every facet of the core along its own normal, voxel by voxel. The wall a ray goes through is a facet, so what it meets is known exactly.
// outward: kind 0, clear air up to a facet on a face; kind 2, the first thing met is on no face, so the ray goes on to the next facet that is
// inward:  kind 1, through papyrus to the first air at least two voxels wide, at a facet on a face; kind 3, that facet is on no face, so the ray goes on
static void looks(const Tile&t,const Loc&W,const B*v,I vy,I vx,float air,const std::vector<int>&F,const std::vector<int>&T,const std::vector<int>&G,const std::vector<float>&th,const U*keys,int reach,int beyond,std::vector<Look>&out){
  const I PX=W.X,PY=W.Y,st[3]={PY*PX,PX,1}; I q[3]; struct Sum{ float far,inside,grey,narrow,wide; }; struct R{ U k; int turn; Sum s; }; std::vector<R> r; auto id=[&](I o,int side){ return t.first[o]+__builtin_popcount(t.P[o]&((1<<side)-1)); };
  for(I i=0;i<t.n;i++) if(F[i]>=0&&W.at(t.vox[i],q)){ uint32_t w=t.A[i]; float n[3]={(float)(int8_t)w,(float)(int8_t)(w>>8),(float)(int8_t)(w>>16)}; float l=1/std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]+1e-9f); int d=t.d[i],ax=d>>1; bool plus=d&1;
    for(int in=0;in<2;in++){ float tm[3],dt[3]; int sg[3]; for(int a=0;a<3;a++){ float u=n[a]*l*(in?-1:1); sg[a]=u>=0?1:-1; dt[a]=std::fabs(u)>1e-6f?1/std::fabs(u):1e9f; tm[a]=dt[a]*.5f; }
      I o=t.vox[i]; if(!in) o+=plus?st[ax]:-st[ax]; tm[ax]=((sg[ax]>0)==(plus!=(bool)in))?dt[ax]:0;      // begin at the middle of the facet's wall
      Sum s={0,0,0,0,0},hs=s; int hit=-1,pend=-1; bool past=false,seen=false; float at=0,out0=0; const float lim=beyond>reach?beyond:reach;
      for(int k=0;k<3*(int)lim+3;k++){ int a=tm[0]<tm[1]?(tm[0]<tm[2]?0:2):(tm[1]<tm[2]?1:2); float to=tm[a]; if(to>(past?lim:reach)) break; I p=o+sg[a]*st[a]; bool y=t.P[o]&64; if(t.P[p]&128) break; bool x=t.P[p]&64; float len=to-at; s.far=to;
        if(y&&len>0){ I z0=o/(PY*PX)-1,y0=o/PX%PY-1,x0=o%PX-1; s.inside+=len; s.grey+=len*std::max(0.f,v[(z0*vy+y0)*vx+x0]-air); }
        at=to; tm[a]+=dt[a]; int side=2*a+(sg[a]>0?1:0);
        if(pend>=0&&!y&&to-out0>=2){ if(F[pend]>=0){ hit=pend; break; } pend=-1; past=true; }      // the air behind was wide enough
        if(!y&&x){ if(seen||!in){ if(seen) (to-out0<2?s.narrow:s.wide)+=1; pend=-1; int f=id(p,side^1); if((!in||past)&&F[f]>=0){ hit=f; hs=s; break; } if(!in) past=true; } }
        else if(y&&!x){ int f=id(o,side); out0=to; seen=true; if(in&&!past){ pend=f; hs=s; } else if(past&&F[f]>=0){ hit=f; hs=s; break; } }
        if(past&&!beyond) break; o=p; }
      if(hit<0) continue; float e=th[hit]-th[i]; int c=e>.5f?-1:e<-.5f?1:0; r.push_back({((U)G[i]<<33)|((U)G[hit]<<2)|(U)((past?2:0)+in),T[hit]-T[i]-c,hs}); } }
  std::sort(r.begin(),r.end(),[](const R&a,const R&b){ return a.k<b.k||(a.k==b.k&&a.turn<b.turn); });
  for(size_t a=0;a<r.size();){ size_t b=a; double f[5]={0,0,0,0,0}; while(b<r.size()&&r[b].k==r[a].k&&r[b].turn==r[a].turn){ const Sum&s=r[b++].s; f[0]+=s.far; f[1]+=s.inside; f[2]+=s.grey; f[3]+=s.narrow; f[4]+=s.wide; }
    out.push_back({keys[r[a].k>>33],keys[(r[a].k>>2)&0x7fffffff],(int)(b-a),(int)(r[a].k&3),r[a].turn,(float)f[0],(float)f[1],(float)f[2],(float)f[3],(float)f[4]}); a=b; } }
// pass 2: the same tile again, now that every patch has its face; keys sorted, face and turn and angle per patch
extern "C" Out* label(ARGS,I np,const U*keys,const int*face,const int*turn,const float*pang,const double*cy,const double*cx,int grow,int reach,int beyond,int want){
  build(v,sh,lo,box,set,s,csh,clo,cbox,ay,ax); Tile&t=K; Out*o=new Out; Loc W(sh,lo,c0,c1); I n=t.n,q[3]; std::vector<int> g(t.pr.size(),-1);
  for(size_t k=0;k<t.pr.size();k++){ const U*h=std::lower_bound(keys,keys+np,t.pk[k]); if(h<keys+np&&*h==t.pk[k]) g[k]=h-keys; }
  std::vector<int> F(n+1,-1),T(n+1,0),Q,G(n+1,-1); std::vector<float> th(n); for(I i=0;i<n;i++){ W.at(t.vox[i],q); th[i]=std::atan2((float)(q[1]-cy[q[0]-lo[0]]),(float)(q[2]-cx[q[0]-lo[0]]))/(2*M_PI); }
  for(I i=0;i<n;i++) if(t.L[i]>=0&&g[t.L[i]]>=0){ int p=g[t.L[i]]; G[i]=p; F[i]=face[p]; T[i]=turn[p]+(int)std::nearbyint(pang[p]-th[i]); }
  for(I i=0;i<n;i++) if(F[i]<0&&t.s[i]) for(int j=0;j<4;j++){ int m=t.nb[j][i]; if(m<n&&F[m]>=0&&t.s[m]==t.s[i]){ Q.push_back(i); break; } }
  std::vector<std::pair<int,int>> put; std::vector<int> pg; for(int k=0;k<grow&&!Q.empty();k++){ put.clear(); pg.clear(); for(int i:Q) for(int j=0;j<4;j++){ int m=t.nb[j][i]; if(m<n&&t.s[m]==t.s[i]&&F[m]>=0){ float e=th[i]-th[m]; put.push_back({F[m],T[m]+(e>.5f?-1:e<-.5f?1:0)}); pg.push_back(G[m]); break; } }
    for(size_t a=0;a<Q.size();a++){ F[Q[a]]=put[a].first; T[Q[a]]=put[a].second; G[Q[a]]=pg[a]; } std::vector<int> next; for(int i:Q) for(int j=0;j<4;j++){ int m=t.nb[j][i]; if(m<n&&F[m]==-1&&t.s[m]==t.s[i]){ F[m]=-2; next.push_back(m); } } for(int i:next) F[i]=-1; Q.swap(next); }
  if(reach) looks(t,W,v,sh[1],sh[2],set[0],F,T,G,th,keys,reach,beyond,o->k);
  if(want) for(I i=0;i<n;i++) if(F[i]>=0&&W.at(t.vox[i],q)){ uint32_t w=t.A[i]; int l=t.L[i]; o->f.push_back({(int)q[0],(int)q[1],(int)q[2],(int8_t)t.d[i],{(int8_t)w,(int8_t)(w>>8),(int8_t)(w>>16)},t.c[i],F[i],T[i],l>=0?t.pk[l]:~0ull}); }
  return o; }
// What pass 2 needs of a tile, small enough to keep: every facet of the core and of a rim as wide as faces can grow. Facets are in the order they
// had; a voxel's are side by side, and who touches whom is worked out again from which sides of which voxels are bare.
struct Held{ I n=0,Y=0,X=0,lo[3],c0[3],c1[3]; std::vector<int> row,vox,first,L; std::vector<B> bare; std::vector<uint32_t> A; std::vector<U> pk;
  int find(I o)const{ I r=o/X; int a=row[r],b=row[r+1]; while(a<b){ int m=(a+b)/2; if(vox[m]<o) a=m+1; else b=m; } return a<row[r+1]&&vox[a]==o?a:-1; }
  int at(int v,int d)const{ return first[v]+__builtin_popcount(bare[v]&((1<<d)-1)); }
  // the facet beside facet d of voxel v, across edge e, and its voxel; n if there is none here
  int beside(int v,int d,int e,int&w)const{ const I step[6]={-Y*X,Y*X,-X,X,-1,1}; w=v; if(bare[v]>>e&1) return at(v,e); I o=vox[v]+step[e]; w=find(o); if(w>=0&&(bare[w]>>d&1)) return at(w,d); w=find(o+step[d]); return w>=0&&(bare[w]>>(e^1)&1)?at(w,e^1):(int)n; } };
extern "C" Held* hold(const I*sh,const I*lo,const I*c0,const I*c1,int rim){
  const Tile&t=K; Held*h=new Held; h->Y=sh[1]+2; h->X=sh[2]+2; I a[3],b[3],q[3]; for(int i=0;i<3;i++){ h->lo[i]=lo[i]; h->c0[i]=c0[i]; h->c1[i]=c1[i]; a[i]=c0[i]-rim; b[i]=c1[i]+rim; }
  Loc W(sh,lo,a,b); std::vector<int> count((sh[0]+2)*h->Y+1,0); I n=0,m=0; for(I i=0;i<t.n;i++) if(W.at(t.vox[i],q)){ m+=!i||t.vox[i]!=t.vox[i-1]; n++; }
  h->n=n; h->A.reserve(n); h->L.reserve(n); h->vox.reserve(m); h->bare.reserve(m); h->first.reserve(m);
  for(I i=0;i<t.n;i++) if(W.at(t.vox[i],q)){ if(!i||t.vox[i]!=t.vox[i-1]){ h->vox.push_back(t.vox[i]); h->bare.push_back(t.P[t.vox[i]]&63); h->first.push_back(h->A.size()); count[t.vox[i]/h->X+1]++; }
    h->A.push_back((t.A[i]&0xffffff)|(uint32_t)(B)t.s[i]<<24); h->L.push_back(t.L[i]); }
  for(size_t i=1;i<count.size();i++) count[i]+=count[i-1]; h->row.swap(count); h->pk=t.pk; return h; }
extern "C" void drop(Held*h){ delete h; }
// pass 2 from what was held: label's answer without building the tile again, except that c and the patch's name are left out
extern "C" Out* finish(Held*h,I np,const U*keys,const int*face,const int*turn,const float*pang,const double*cy,const double*cx,int grow){
  const I n=h->n,PX=h->X,PY=h->Y; Out*o=new Out; std::vector<int> F(n+1,-1),T(n+1,0),g(h->pk.size(),-1); std::vector<float> th(n);
  for(size_t k=0;k<g.size();k++){ const U*u=std::lower_bound(keys,keys+np,h->pk[k]); if(u<keys+np&&*u==h->pk[k]) g[k]=u-keys; }
  auto s=[&](int i){ return h->A[i]>>24; }; I m=h->vox.size();
  for(I v=0;v<m;v++){ I w=h->vox[v],z=w/(PY*PX)-1,y=w/PX%PY-1+h->lo[1],x=w%PX-1+h->lo[2]; float a=std::atan2((float)(y-cy[z]),(float)(x-cx[z]))/(2*M_PI);
    for(int i=h->first[v],e=i+__builtin_popcount(h->bare[v]);i<e;i++){ th[i]=a; int l=h->L[i]; if(l>=0&&g[l]>=0){ int p=g[l]; F[i]=face[p]; T[i]=turn[p]+(int)std::nearbyint(pang[p]-a); } } }
  struct At{ int i,v,d; }; std::vector<At> Q,next; std::vector<std::pair<int,int>> put; int w;
  for(I v=0;v<m;v++){ int i=h->first[v]; for(int b=h->bare[v];b;b&=b-1,i++) if(F[i]<0&&s(i)){ int d=__builtin_ctz(b); for(int j=0;j<4;j++){ int k=h->beside(v,d,TAN[d][j],w); if(k<n&&F[k]>=0&&s(k)==s(i)){ Q.push_back({i,(int)v,d}); break; } } } }
  auto side=[&](int k,int v){ int r=k-h->first[v],b=h->bare[v]; while(r--) b&=b-1; return __builtin_ctz(b); };
  for(int k=0;k<grow&&!Q.empty();k++){ put.clear();
    for(const At&q:Q) for(int j=0;j<4;j++){ int f=h->beside(q.v,q.d,TAN[q.d][j],w); if(f<n&&s(f)==s(q.i)&&F[f]>=0){ float e=th[q.i]-th[f]; put.push_back({F[f],T[f]+(e>.5f?-1:e<-.5f?1:0)}); break; } }
    for(size_t a=0;a<Q.size();a++){ F[Q[a].i]=put[a].first; T[Q[a].i]=put[a].second; } next.clear();
    for(const At&q:Q) for(int j=0;j<4;j++){ int f=h->beside(q.v,q.d,TAN[q.d][j],w); if(f<n&&F[f]==-1&&s(f)==s(q.i)){ F[f]=-2; next.push_back({f,w,side(f,w)}); } }
    for(const At&q:next) F[q.i]=-1; Q.swap(next); }
  for(I v=0;v<m;v++){ I c=h->vox[v],q[3]={c/(PY*PX)-1+h->lo[0],c/PX%PY-1+h->lo[1],c%PX-1+h->lo[2]}; bool in=true; for(int a=0;a<3;a++) in&=q[a]>=h->c0[a]&&q[a]<h->c1[a]; if(!in) continue;
    int i=h->first[v]; for(int b=h->bare[v];b;b&=b-1,i++) if(F[i]>=0){ uint32_t u=h->A[i]; o->f.push_back({(int)q[0],(int)q[1],(int)q[2],(int8_t)__builtin_ctz(b),{(int8_t)u,(int8_t)(u>>8),(int8_t)(u>>16)},0,F[i],T[i],~0ull}); } }
  return o; }
extern "C" void sizes(Out*o,I*q){ q[0]=o->p.size(); q[1]=o->e.size(); q[2]=o->f.size(); q[3]=o->facets; q[4]=o->k.size(); }
extern "C" void take(Out*o,void*p,void*e,void*f,void*k){ if(k) memcpy(k,o->k.data(),o->k.size()*sizeof(Look)); if(p) memcpy(p,o->p.data(),o->p.size()*sizeof(Patch)); if(e) memcpy(e,o->e.data(),o->e.size()*sizeof(Edge)); if(f) memcpy(f,o->f.data(),o->f.size()*sizeof(Facet)); delete o; }
