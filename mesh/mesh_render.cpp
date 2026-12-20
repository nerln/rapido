// SPDX-License-Identifier: MIT
// Sample a sparse, immutable level-zero uint8 CT. No math contractions.
#include <cstdint>
#include <cmath>
#include <cstddef>
using U8 = std::uint8_t;
static inline double lerp(double a,double b,double t) {
    return a+(b-a)*t;
}

struct CT {
    const std::uintptr_t *table;
    int sz,sy,sx,ny,nx;

    const U8 *at(int z,int y,int x) const {
        auto id=((size_t(z>>7)*ny+(y>>7))*nx+(x>>7));
        auto address=table[id];
        if (!address) return nullptr;
        return reinterpret_cast<const U8*>(address) + ((z&127)<<14) + ((y&127)<<7) + (x&127);
    }

    bool sample(double z,double y,double x,U8& out) const {
        if (!(x>=0. && x<sx-1 && y>=0. && y<sy-1 && z>=0. && z<sz-1)) return false;
        int i=int(x),j=int(y),k=int(z);
        double fx=x-i, fy=y-j, fz=z-k;
        const U8 *p=at(k,j,i);
        if (!p) return false;
        double a,b,c,d;
        if ((i&127)!=127 && (j&127)!=127 && (k&127)!=127) {
            a=lerp(p[0],p[1],fx);
            b=lerp(p[128],p[129],fx);
            c=lerp(p[16384],p[16385],fx);
            d=lerp(p[16512],p[16513],fx);
        } else {
            auto line=[&](int iz,int iy,double& value) {
                auto p0=at(iz,iy,i);
                auto p1=at(iz,iy,i+1);
                if (!p0 || !p1) return false;
                value=lerp(*p0,*p1,fx);
                return true;
            };
            if (!(line(k,j,a)&&line(k,j+1,b)&&line(k+1,j,c)&&line(k+1,j+1,d))) return false;
        }
        double t=lerp(lerp(a,b,fy),lerp(c,d,fy),fz);
        out=U8(int(t+0.5));
        return true;
    }
};

extern "C" int render_rows(const std::uintptr_t *ptr,int sz,int sy,int sx,
        const double *corners,const double *normals,const U8 *valid,const U8 *changed,
        int rows,int cols,int start,int stop,U8 *out) {
    if (!ptr||!corners||!normals||!valid||!changed||!out||start<0||stop>=rows||stop<start) return -1;
    CT ct{ptr,sz,sy,sx,(sy+127)/128,(sx+127)/128};
    constexpr int stride=20;
    size_t width=cols*stride, pitch=width*rows*stride;
    for (int r=start;r<stop;++r) for(int col=0;col<cols-1;++col) {
        size_t cell=size_t(r)*(cols-1)+col;
        if (!changed[cell]) continue;
        const double *p=corners+cell*12, *n=normals+cell*12;
        for(int dy=0;dy<stride;++dy) {
            double v=(dy+0.5)/stride;
            U8 *line=out+(r*stride+dy)*width+col*stride;
            for(int dx=0;dx<stride;++dx) {
                double u=(dx+0.5)/stride;
                const double *normal=n+3*((dy>=10)*2+(dx>=10));
                if (!valid[cell] || (normal[0]==0 && normal[1]==0 && normal[2]==0)) {
                    for(int k=0;k<17;++k) line[dx+k*pitch]=0;
                    continue;
                }
                double q[3];
                for(int a=0;a<3;++a)
                    q[a]=lerp(lerp(p[a],p[3+a],u),lerp(p[6+a],p[9+a],u),v);
                for(int k=0;k<17;++k) {
                    double shift=k-7.5;
                    if(!ct.sample(q[2]+shift*normal[2],q[1]+shift*normal[1],q[0]+shift*normal[0],
                                  line[dx+k*pitch])) return 1;
                }
            }
        }
    }
    return 0;
}
