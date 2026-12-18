"""MH de independência local, não centrado em p e log(sqrt(a)), com ou sem átomo."""
import numpy as np
from scipy import special


def atualizar(z,a,p,e,g,v,n,pg,gg,mu,sd,prior,u,normal,xp=np,sp=special):
    """Mantém (z+pG)/sqrt(a). pg=G'Pz, gg=G'PG. v é meia variância.
    Retorna z',a',p',aceite. u tem três linhas iid uniformes em (0,1).
    A proposta usa a informação de Fisher conjunta. A decisão usa Poisson exato.
    """
    def local(z,a,p,pg):
        m=xp.exp(z-a*v)
        t=m+p*g
        dz=z+p*g-2*a*v
        dx=m*dz
        dp=g*(1-m)
        r=n/t-e
        w=e/t
        # log priori sobre dh dp contém h pelo intercepto livre.
        gx=1+(r*dx).sum(0)-p*pg/a
        gp=(r*dp).sum(0)+pg/a
        xx=(w*dx**2).sum(0)+p*p*gg/a+1.
        pp=(w*dp**2).sum(0)+gg/a+1.
        cross=(w*dx*dp).sum(0)-p*gg/a
        if prior=='calibrado':
            gp=gp+(mu-p)/sd**2
            pp=pp+1/sd**2
        # Marginal em p e condicional em log(sqrt(a)).
        tau=1/xp.sqrt(pp-cross**2/xx)
        center=xp.clip(p+tau**2*(gp-cross*gx/xx),-7*tau,.15+7*tau)
        sgn=xp.where(center>.075,-1.,1.)
        left=sp.ndtr(xp.minimum(-sgn*center/tau,sgn*(.15-center)/tau))
        right=sp.ndtr(xp.maximum(-sgn*center/tau,sgn*(.15-center)/tau))
        logz=xp.log(right-left)+xp.log(tau)+.5*np.log(2*np.pi)
        odds=xp.log(.15)-.5*(center/tau)**2-logz
        # Densidade em relação à medida de Lebesgue mais o átomo.
        def lq(y,h):
            q=-.5*((y-center)/tau)**2-logz
            if prior=='misto':
                q=xp.where(y==0,odds,q)-xp.logaddexp(odds,0.)
            return q+.5*xp.log(xx)-.5*xx*(h-(gx-cross*(y-p))/xx)**2
        pp=center+sgn*tau*sp.ndtri(xp.clip(left+u[0]*(right-left),1.e-300,1.-1.e-15))
        if prior=='misto':
            pp=xp.where(xp.log(u[1])<-xp.logaddexp(-odds,0.),0.,pp)
        h=(gx-cross*(pp-p))/xx+normal/xp.sqrt(xx)
        return t,pp,h,lq
    t,pp,h,forward=local(z,a,p,pg)
    scale=xp.exp(h)
    aa=a*scale**2
    c=p-pp/scale
    zz=scale*(z+c*g)
    tt,_,_,reverse=local(zz,aa,pp,scale*(pg+c*gg))
    lr=h-c*(pg+.5*c*gg)/a+reverse(p,-h)-forward(pp,h)
    if prior=='misto':
        lr+=xp.log(.15)*(xp.asarray(pp==0,dtype=float)-xp.asarray(p==0,dtype=float))
    if prior=='calibrado':
        lr+=.5*((p-mu)**2-(pp-mu)**2)/sd**2
    lr+=(n*xp.log(tt/t)-e*(tt-t)).sum(0)
    ok=(xp.log(u[2])<lr)&(aa>.25)&(aa<4)&(pp>=0)&(pp<.15)
    return xp.where(ok,zz,z),xp.where(ok,aa,a),xp.where(ok,pp,p),ok
