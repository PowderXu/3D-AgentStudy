// Two-sided integer-centre pinhole depth rasterizer. Coordinates before
// clipping are (u*z,v*z,z), allowing faces that cross the eye plane.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
constexpr int W=256,H=192,N=W*H;
constexpr double Near=.035;
struct Pt {
    double x,y,z;
    Pt project() const {return {x/z,y/z,1/z};}
    Pt clipped(Pt b) const {
        double s=(Near-z)/(b.z-z);
        return {x+s*(b.x-x),y+s*(b.y-y),Near};
    }
};
struct Bounds {
    int x0=W,x1=-1,y0=H,y1=-1;
};
inline void triangle(Pt a,Pt b,Pt c,float *d,Bounds &box){
    int x0=max(0,(int)ceil(min({a.x,b.x,c.x})));
    int x1=min(W-1,(int)floor(max({a.x,b.x,c.x})));
    if(x0>x1)return;
    int y0=max(0,(int)ceil(min({a.y,b.y,c.y})));
    int y1=min(H-1,(int)floor(max({a.y,b.y,c.y})));
    if(y0>y1)return;
    double u=b.x-a.x,v=b.y-a.y,r=c.x-a.x,s=c.y-a.y;
    double det=u*s-v*r;
    if(abs(det)<1e-12)return;
    box.x0=min(box.x0,x0);box.x1=max(box.x1,x1);
    box.y0=min(box.y0,y0);box.y1=max(box.y1,y1);
    double dx=s/det,ex=-v/det;
    for(int y=y0;y<=y1;y++){
        double h=((x0-a.x)*s-(y-a.y)*r)/det;
        double k=((y-a.y)*u-(x0-a.x)*v)/det;
        float *row=d+W*y;
        for(int x=x0;x<=x1;x++,h+=dx,k+=ex){
            if(h>=-1e-9 && k>=-1e-9 && h+k<=1.000000001){
                double z=1/(a.z+h*(b.z-a.z)+k*(c.z-a.z));
                if(z<row[x])row[x]=z;
            }
        }
    }
}
inline Pt project(const double *p,const double *v){
    auto dot=[&](const double *a){return a[0]*v[0]+a[1]*v[1]+a[2]*v[2]+a[3];};
    return {dot(p),dot(p+4),dot(p+8)};
}
static Bounds render(int nv,const double *v,int nf,const int *f,const double *p,float *d,vector<Pt>&a){
    Bounds box;
    for(int i=0;i<nv;i++){
        Pt b=project(p,v+i*3);
        a[i]=b.z>=Near? b.project():Pt{0,0,0};
    }
    for(int i=0;i<nf;i++,f+=3){
        Pt b=a[f[0]],c=a[f[1]],e=a[f[2]];
        if(b.z && c.z && e.z)triangle(b,c,e,d,box);
        else if(b.z || c.z || e.z){
            Pt q[4],prev=project(p,v+3*f[2]); int n=0;
            for(int j=0;j<3;j++){
                Pt t=project(p,v+3*f[j]);
                if((t.z>=Near)!=(prev.z>=Near)) q[n++]=prev.clipped(t).project();
                if(t.z>=Near)q[n++]=t.project();
                prev=t;
            }
            for(int j=2;j<n;j++)triangle(q[0],q[j-1],q[j],d,box);
        }
    }
    return box;
}
extern "C" void layers(int nv,const double*v,int nf,const int*f,int count,const double*p,float*d){
    vector<Pt>a(nv);
    for(int i=0;i<count;i++)render(nv,v,nf,f,p+i*12,d+i*N,a);
}
// Bounded influence at outliers, with separate scales for fine alignment,
// 5 cm agreement and foreground / background separation.
inline float quality(float a){
    float q=a*a;
    return .40f/(1+q*900.f)+.32f/(1+q*q*160000.f)+.28f/(1+q*45.f);
}
inline bool visible(const double *p,const double *b){
    int mask=31;
    for(int i=0;i<8 && mask;i++){
        double v[]={b[3*(i&1)],b[1+3*((i>>1)&1)],b[2+3*(i>>2)]};
        Pt a=project(p,v);
        mask&=(a.z<Near) | ((a.x<0)<<1) | ((a.y<0)<<2) |
               ((a.x>(W-1)*a.z)<<3) | ((a.y>(H-1)*a.z)<<4);
    }
    return !mask;
}
extern "C" void score(int nv,const double*v,int nf,const int*f,int count,const double*p,
        const double*bounds,const int*frames,const float*bg,const float*obs,const float*weight,const float*rgb,double*out){
    vector<Pt>a(nv);
    vector<float> d(N,INFINITY);
    for(int i=0;i<count;i++,p+=12,out+=7){
        if(!visible(p,bounds))continue;
        int off=frames[i]*N;
        Bounds box=render(nv,v,nf,f,p,d.data(),a);
        double sum=0,hits=0,size=0,own=0,err=0;
        // Score actual visible occluding contours. Only the foreground
        // side votes, so a crop or a more distant hidden edge cannot vote.
        if(rgb){
            for(int y=box.y0;y<=box.y1;y++)for(int x=box.x0;x<=box.x1;x++){
                int j=y*W+x,k=off+j;
                if(d[j]>=bg[k])continue;
                auto edge=[&](int step,int channel){
                    float gap=min(d[j+step],bg[k+step])-d[j];
                    if(gap>.045f){
                        float w=min(1.f,gap*8);
                        out[5]+=w*rgb[2*(step>0?k:k+step)+channel];out[6]+=w;
                    }
                };
                if(x>0)edge(-1,0);
                if(x<W-1)edge(1,0);
                if(y>0)edge(-W,1);
                if(y<H-1)edge(W,1);
            }
        }
        for(int y=box.y0;y<=box.y1;y++){
            for(int j=y*W+box.x0;j<=y*W+box.x1;j++){
                int k=j+off;
                if(d[j]<bg[k]){
                    float w=weight[k],r=abs(d[j]-obs[k]),s=abs(bg[k]-obs[k]);
                    sum+=w*(quality(r)-quality(s));
                    hits+=w*((r<=.05f)-(s<=.05f));
                    size+=w;own+=w*(r<=.05f);
                    err+=w*(min(s,.3f)-min(r,.3f));
                }
                d[j]=INFINITY;
            }
        }
        out[0]=sum; out[1]=hits; out[2]=size; out[3]=own; out[4]=err;
    }
}
