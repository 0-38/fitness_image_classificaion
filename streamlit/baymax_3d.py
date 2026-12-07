"""FitVision 3D mascot. Procedural mesh inspired by the supplied Baymax reference.
No external models, textures, downloads or additional packages required.
X=left/right, Y=depth (negative is front), Z=height.
"""
import io
import numpy as np
from PIL import Image, ImageDraw, ImageColor

REGIONS = ("어깨", "팔", "등", "코어", "하체")
STOPS = [(0, '#FFFFFF'), (1, '#EEA49D'), (2, '#EC6655'), (3, '#D9332D'), (4, '#AB1927')]


def armor_color(score):
    s = float(np.clip(score, 0, 4))
    for (a, c), (b, d) in zip(STOPS, STOPS[1:]):
        if s <= b:
            x, y = np.array(ImageColor.getrgb(c)), np.array(ImageColor.getrgb(d))
            return tuple(np.round(x + (y-x)*(s-a)/(b-a)).astype(int))
    return ImageColor.getrgb(STOPS[-1][1])


def tint(color, factor):
    rgb = np.array(ImageColor.getrgb(color) if isinstance(color, str) else color)
    return tuple(np.clip(np.round(rgb*factor), 0, 255).astype(int))


def ellipsoid(center, radii, tilt=0, pear=0):
    center, radii = np.asarray(center), np.asarray(radii)
    c, s = np.cos(tilt), np.sin(tilt)
    R = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    def surface(u, v, offset=0):
        # A pear-shaped torso has a smaller upper half and fuller belly.
        f = 1 - pear*np.cos(u)
        p = np.stack([np.sin(u)*np.cos(v)*f, np.sin(u)*np.sin(v)*f, np.cos(u)], axis=-1)
        return (p*(radii+offset)) @ R.T + center
    return surface


def mesh(surface, urange=(0,np.pi), vrange=(0,2*np.pi), offset=0, n=40, m=26, color='#FFFFFF', metal=False, name=''):
    u,v = np.meshgrid(np.linspace(*urange,m+1), np.linspace(*vrange,n+1), indexing='ij')
    xyz = surface(u,v,offset).reshape(-1,3)
    a = np.arange(m)[:,None]*(n+1)+np.arange(n)[None,:]
    a=a.ravel(); b=a+n+1
    # Orient the triangles outwards.
    faces=np.concatenate([np.stack([a,b,a+1],1), np.stack([a+1,b,b+1],1)])
    rgb=ImageColor.getrgb(color) if isinstance(color,str) else color
    return dict(v=xyz, f=faces, color=rgb, metal=metal, name=name)


def build_model(scores, detail=40):
    score=dict(zip(REGIONS,scores)) if not isinstance(scores,dict) else scores
    parts=[]
    pi=np.pi
    def add(surf, color='#FAFCFF', name='흰색 바디', u=(0,pi), v=(0,2*pi), off=0, metal=False, quality=None):
        n=quality or detail
        # Preserve enough samples for narrow curved panels.
        parts.append(mesh(surf,u,v,off,n=max(8,round(n*(v[1]-v[0])/(2*pi))),m=max(5,round(n*.65*(u[1]-u[0])/pi)),color=color,metal=metal,name=name))
    def panel(surf, region, u, v, off=.038, accent=False):
        val=score.get(region,0)
        if val<=0: return
        # A dark lip plus an inset colored shell on the exact same body surface.
        rgb=armor_color(val)
        add(surf,tint(rgb,.52),region,u,v,off,True)
        du=min(.026,(u[1]-u[0])*.10); dv=min(.035,(v[1]-v[0])*.10)
        add(surf,rgb,region,(u[0]+du,u[1]-du),(v[0]+dv,v[1]-dv),off+.012,True)
        if accent:
            mid=(u[0]+u[1])/2
            add(surf,tint(rgb,.78),region,(mid-.025,mid+.025),(v[0]+dv*2,v[1]-dv*2),off+.017,True)
    # Pear-shaped inflated torso, short neck and small oblong head.
    torso=ellipsoid((0,0,2.16),(1.03,.77,1.30),pear=.26)
    add(torso)
    add(ellipsoid((0,0,3.38),(.25,.24,.24)))
    head=ellipsoid((0,-.045,3.67),(.55,.38,.31))
    add(head)
    # Two black eyes joined by a straight thin line, tangent to the head.
    for sign in (-1,1):
        add(ellipsoid((sign*.225,-.392,3.68),(.064,.034,.071)), '#151B24','얼굴',quality=26)
    add(ellipsoid((0,-.429,3.68),(.230,.015,.011)), '#151B24','얼굴',quality=28)
    # Tiny healthcare access port, subtle and white on chest.
    add(ellipsoid((.36,-.590,2.86),(.112,.055,.098)), '#D8E0E8','가슴 포트',quality=24)
    add(ellipsoid((.36,-.625,2.86),(.086,.035,.074)), '#F5F8FA','가슴 포트',quality=24)
    # Arms follow the rounded silhouette rather than protruding as separate blocks.
    for sign in (-1,1):
        arm=ellipsoid((sign*1.035,0,2.18),(.36,.40,.99),tilt=-sign*.32,pear=.04)
        add(arm)
        hand=ellipsoid((sign*1.32,-.025,1.34),(.235,.25,.31),tilt=-sign*.20)
        add(hand)
        add(ellipsoid((sign*1.13,-.14,1.39),(.11,.14,.20),tilt=sign*.40))
        # Shoulder armor hugs the top of the upper arm, wraps front/side/back.
        panel(arm,'어깨',(.25,.92),(-.45,2*pi-.55),off=.045,accent=True)
        # Biceps/triceps and forearm shells, separated at elbow.
        for u in ((1.04,1.63),(1.73,2.56)):
            for v in ((.07,pi-.07),(pi+.07,2*pi-.07)):
                panel(arm,'팔',u,v,off=.035,accent=True)
        # Puffy short legs and feet. Armor wraps around thigh and shin.
        leg=ellipsoid((sign*.46,.035,.77),(.43,.46,.75),tilt=sign*.04,pear=-.06)
        add(leg)
        add(ellipsoid((sign*.46,-.085,.24),(.41,.49,.23)))
        for u in ((.97,1.77),(1.88,2.63)):
            for v in ((.055,pi-.055),(pi+.055,2*pi-.055)):
                panel(leg,'하체',u,v,off=.04,accent=True)
    # Back armor is on the actual rear surface (+Y), wrapping around the flanks.
    for v in ((-.12,pi/2-.055),(pi/2+.055,pi+.12)):
        panel(torso,'등',(.62,1.54),v,off=.048,accent=True)
    # Abdominal armor on the front and sides; segmented along the abdomen.
    for u in ((1.60,1.88),(1.95,2.22)):
        for v in ((pi-.10,1.5*pi-.045),(1.5*pi+.045,2*pi+.10)):
            panel(torso,'코어',u,v,off=.045)
    return parts


def camera_eye(angle=0, elevation=7):
    a,e=np.radians([angle,elevation])
    return np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)])


def render_png(scores, size=640, angle=0):
    """Depth-buffered, smoothly shaded PNG of the same geometry as the 3D view."""
    # No OpenGL context, browser, Kaleido or external model needed for thumbnails.
    n = int(size*1.25)
    eye=camera_eye(angle,3); right=np.cross([0,0,1],eye); right/=np.linalg.norm(right)
    up=np.cross(eye,right); center=np.array([0,0,1.99]); zoom=n/4.35
    light=np.array([-.38,-.7,.94]); light/=np.linalg.norm(light)
    half=light+eye; half/=max(np.linalg.norm(half),1e-8)
    pixels=np.zeros((n,n,4),np.uint8); depth=np.full((n,n),-np.inf,dtype=np.float32)
    for p in build_model(scores,detail=44):
        vs=p['v']-center; f=p['f']; tri=vs[f]
        face_n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); lens=np.linalg.norm(face_n,axis=1)
        # Average adjacent face normals to create the soft inflatable surface.
        vn=np.zeros_like(vs)
        for j in range(3): np.add.at(vn,f[:,j],face_n)
        vn/=np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-10)
        illum=(.63 if p['metal'] else .74)+(.36 if p['metal'] else .25)*np.maximum(vn@light,0)
        spec=(.36 if p['metal'] else .065)*np.maximum(vn@half,0)**(22 if p['metal'] else 8)
        rgb=np.clip(np.asarray(p['color'])[None,:]*illum[:,None]+255*spec[:,None],0,255)
        xy=np.stack([n/2+vs@right*zoom,n/2-vs@up*zoom],1); zz=vs@eye
        for ids in f[(face_n@eye>1e-8)&(lens>1e-9)]:
            t=xy[ids]; x0=max(0,int(np.floor(t[:,0].min()))); x1=min(n-1,int(np.ceil(t[:,0].max())))
            y0=max(0,int(np.floor(t[:,1].min()))); y1=min(n-1,int(np.ceil(t[:,1].max())))
            if x1<x0 or y1<y0: continue
            a,b,c=t; v0=b-a; v1=c-a; den=v0[0]*v1[1]-v0[1]*v1[0]
            if abs(den)<1e-8: continue
            yy,xx=np.ogrid[y0:y1+1,x0:x1+1]; dx=xx+.5-a[0]; dy=yy+.5-a[1]
            wb=(dx*v1[1]-dy*v1[0])/den; wc=(v0[0]*dy-v0[1]*dx)/den; wa=1-wb-wc
            z=wa*zz[ids[0]]+wb*zz[ids[1]]+wc*zz[ids[2]]
            block=depth[y0:y1+1,x0:x1+1]; mask=(wa>=-1e-6)&(wb>=-1e-6)&(wc>=-1e-6)&(z>block)
            if not mask.any(): continue
            block[mask]=z[mask]
            tile=pixels[y0:y1+1,x0:x1+1]; tile[mask,:3]=np.clip(wa[mask,None]*rgb[ids[0]]+wb[mask,None]*rgb[ids[1]]+wc[mask,None]*rgb[ids[2]],0,255).astype(np.uint8); tile[mask,3]=255
    out=io.BytesIO(); Image.fromarray(pixels).resize((size,size),Image.Resampling.LANCZOS).save(out,format='PNG'); return out.getvalue()


def figure(scores, angle=0):
    import plotly.graph_objects as go
    fig=go.Figure()
    # Merge equal-material mesh pieces to keep the browser payload small.
    groups={}
    for p in build_model(scores,detail=56):
        key=(p['color'],p['metal'],p['name'])
        v,f=groups.setdefault(key,([],[])); f.append(p['f']+sum(len(x) for x in v)); v.append(p['v'])
    for (color,metal,name),(v,f) in groups.items():
        v=np.concatenate(v); f=np.concatenate(f)
        fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
            color='rgb(%d,%d,%d)'%color, flatshading=False, name=name, showlegend=False, hoverinfo='skip',
            lighting=dict(ambient=.78 if not metal else .68,diffuse=.78,specular=.24 if not metal else .85,roughness=.52 if not metal else .24,fresnel=.05),
            lightposition=dict(x=-3,y=-5,z=7)))
    eye=camera_eye(angle)*2.1
    axis=dict(visible=False,showgrid=False,zeroline=False,showbackground=False)
    fig.update_layout(height=520,margin=dict(l=0,r=0,t=0,b=0),paper_bgcolor='#F2F5F9',
        scene=dict(xaxis=dict(axis,range=[-1.85,1.85]),yaxis=dict(axis,range=[-1.85,1.85]),zaxis=dict(axis,range=[-.10,4.15]),
            aspectmode='manual',aspectratio=dict(x=3.7/4.25,y=3.7/4.25,z=1),bgcolor='#F2F5F9',dragmode='orbit',
            camera=dict(eye=dict(zip(('x','y','z'),eye)),up=dict(x=0,y=0,z=1),projection=dict(type='orthographic'))),
        uirevision=f'angle-{angle}')
    return fig
