// Strict triangle crossings against a static AABB tree. Surface tangencies
// and coplanar support contacts are deliberately excluded.
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;

struct V {
    double v[3];
    double operator[](int i)const{return v[i];}
    V operator-(V b)const{return {v[0]-b[0],v[1]-b[1],v[2]-b[2]};}
    V cross(V b)const{return {v[1]*b[2]-v[2]*b[1],v[2]*b[0]-v[0]*b[2],v[0]*b[1]-v[1]*b[0]};}
    double dot(V b)const{return v[0]*b[0]+v[1]*b[1]+v[2]*b[2];}
};
struct Box {
    double lo[3]={1e20,1e20,1e20}, hi[3]={-1e20,-1e20,-1e20};
    void add(V p){for(int i=0;i<3;i++){lo[i]=min(lo[i],p[i]);hi[i]=max(hi[i],p[i]);}}
    bool overlaps(const Box &b)const{
        for(int i=0;i<3;i++)if(lo[i]>b.hi[i]||hi[i]<b.lo[i])return false;
        return true;
    }
};
struct Tri {
    V a,b,c,u,v,n;
    Box box;
    Tri(const V*vertices,const int *f):a(vertices[f[0]]),b(vertices[f[1]]),c(vertices[f[2]]),
        u(b-a),v(c-a),n(u.cross(v)){box.add(a);box.add(b);box.add(c);}
    bool straddles(const Tri&t)const{
        double x=n.dot(t.a-a),y=n.dot(t.b-a),z=n.dot(t.c-a);
        double eps=0.00005*sqrt(n.dot(n));
        return min({x,y,z}) < -eps && max({x,y,z}) > eps;
    }
    bool crosses(V p,V q)const{
        V edge=q-p,r=edge.cross(v),s=p-a;
        double det=u.dot(r);
        if(abs(det)<1e-18)return false;
        double h=s.dot(r)/det,k=edge.dot(s.cross(u))/det;
        if(h<0||k<0||h+k>1)return false;
        double d=v.dot(s.cross(u))/det;
        return d>0 && d<1;
    }
    bool edges(const Tri &t)const{return crosses(t.a,t.b)||crosses(t.b,t.c)||crosses(t.c,t.a);}
    bool intersects(const Tri&t)const{
        return box.overlaps(t.box)&&straddles(t)&&t.straddles(*this)&&(edges(t)||t.edges(*this));
    }
};
struct Node{
    Box b;
    int lo,hi,left=-1,right=-1;
};
struct Tree {
    vector<Tri> tris;
    vector<Node> nodes;
    int build(int lo,int hi){
        Node n;
        n.lo=lo;n.hi=hi;
        for(int i=lo;i<hi;i++){n.b.add(tris[i].a);n.b.add(tris[i].b);n.b.add(tris[i].c);}
        int j=nodes.size();nodes.push_back(n);
        if(hi-lo>8){
            int axis=0,mid=(lo+hi)/2;
            for(int k=1;k<3;k++)if(n.b.hi[k]-n.b.lo[k]>n.b.hi[axis]-n.b.lo[axis])axis=k;
            nth_element(tris.begin()+lo,tris.begin()+mid,tris.begin()+hi,[axis](const Tri& a,const Tri& b){
                return a.box.lo[axis]+a.box.hi[axis]<b.box.lo[axis]+b.box.hi[axis];});
            n.left=build(lo,mid);
            n.right=build(mid,hi);
            nodes[j]=n;
        }
        return j;
    }
    int count(int i,const Tri&t)const{
        auto &n=nodes[i];if(!n.b.overlaps(t.box))return 0;
        if(n.left>=0)return count(n.left,t)+count(n.right,t);
        int hits=0;
        for(int j=n.lo;j<n.hi;j++)hits+=tris[j].intersects(t);
        return hits;
    }
};

extern "C" int collisions(const V*va,const int*fa,int na,const V*vb,const int*fb,int nb){
    Tree t;t.tris.reserve(nb);
    for(int i=0;i<nb;i++)t.tris.emplace_back(vb,fb+3*i);
    t.build(0,nb);
    int hits=0;
    for(int i=0;i<na;i++)hits+=t.count(0,Tri(va,fa+3*i));
    return hits;
}
