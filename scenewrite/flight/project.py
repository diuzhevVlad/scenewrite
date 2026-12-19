"""Static projective textures with a depth test in every candidate training camera."""

import moderngl as gl
import numpy as np

from .data import Sources

VERTEX = """#version 430
uniform mat4 eye;
uniform vec2 scale;
in vec3 xyz;
out vec3 world;
out float z;
void main(){
    vec3 cam=(eye*vec4(xyz,1)).xyz;
    z=cam.z;
    // OpenCV coordinates. Texture row 0 and framebuffer row 0 both mean image top.
    const float near=.035, far=120.;
    gl_Position=vec4(cam.xy*scale, ((far+near)*z-2*near*far)/(far-near), z);
    world=xyz;
}
"""
DEPTH = """#version 430
in float z;
out float depth;
void main(){depth=z;}
"""
COMPOSITE = """#version 430
in vec3 world;
uniform sampler2DArray photos;
uniform sampler2DArray depths;
uniform sampler2D splats;
uniform vec3 center;
uniform mat4 cameras[32];
uniform vec4 optics[32];
uniform int count;
out vec4 color;
void main(){
    vec3 N=normalize(cross(dFdx(world),dFdy(world)));
    vec3 base=texelFetch(splats,ivec2(gl_FragCoord.xy),0).rgb;
    vec3 ray=world-center;
    float dst=length(ray);
    ray/=dst;
    if(dot(N,ray)>0.) N=-N;
    vec3 sum=vec3(0);
    float mass=0.;
    for(int i=0;i<count;i++){
        vec3 p=(cameras[i]*vec4(world,1)).xyz;
        if(p.z<=.035)continue;
        vec2 uv=optics[i].xy*p.xy/p.z+vec2(.5);
        vec2 edge=min(uv,1.-uv);
        float margin=min(edge.x,edge.y);
        if(margin<.002)continue;
        vec3 coord=vec3(uv,optics[i].z);
        float depth=textureLod(depths,coord,0.).x;
        vec3 direction=(p*mat3(cameras[i]))/length(p);
        float face=-dot(N,direction);
        if(face<.055||abs(depth-p.z)>.004+.002*p.z/max(.1,face))continue;
        float sim=dot(direction,ray);
        float w=smoothstep(.002,.043,margin)*sqrt(face)*exp(12.*(sim-1.))
                *clamp(dst/length(p),.2,2.);
        vec3 sampleRGB=textureLod(photos,coord,0.).rgb;
        w*=optics[i].w;
        sum+=sampleRGB*w;
        mass+=w;
    }
    vec3 projected=sum/max(.000001,mass);
    float blend=.93*smoothstep(.0,.115,mass);
    color=vec4(mix(base,projected,blend),1.);
}
"""


class Projector:
    def __init__(self, mesh, views, width, height, neighbors, extra=()):
        if not 1 <= neighbors <= 32:
            raise ValueError("Choose 1 to 32 projected views")
        self.width = width
        self.height = height
        self.source = Sources(views, extra)
        self.n = min(len(self.source.poses), neighbors)
        self.eye = np.linalg.inv(self.source.poses).astype("f")
        ctx = self.ctx = gl.create_standalone_context(require=430, backend="egl")
        print("GL", ctx.info["GL_RENDERER"])
        ctx.enable(gl.DEPTH_TEST)
        buf = ctx.buffer(np.load(mesh)["triangles"].astype("f").tobytes())

        def make(shader):
            prog = ctx.program(vertex_shader=VERTEX, fragment_shader=shader)
            return prog, ctx.vertex_array(prog, [(buf, "3f", "xyz")])

        depth, geometry = make(DEPTH)
        self.prog, self.geometry = make(COMPOSITE)
        w, h = self.source.w, self.source.h
        shape = (w, h, len(self.eye))
        self.photos = ctx.texture_array(shape, 3)
        self.depths = ctx.texture_array(shape, 1, dtype="f4")
        self.depths.filter = gl.NEAREST, gl.NEAREST
        fbo = ctx.simple_framebuffer((w, h), components=1, dtype="f4")
        fbo.use()
        for i, (eye, focal) in enumerate(zip(self.eye, self.source.focal)):
            vp = (0, 0, i, w, h, 1)
            self.photos.write(self.source.read(i).tobytes(), viewport=vp)
            fbo.clear()
            depth["eye"].write(eye.T.tobytes())
            depth["scale"].value = (2 * focal, 2 * focal * w / h)
            geometry.render()
            self.depths.write(fbo.read(components=1, dtype="f4"), viewport=vp)
        fbo.release()
        self.base = ctx.texture((width, height), 3)
        self.output = ctx.texture((width, height), 3)
        self.fbo = ctx.framebuffer(self.output, ctx.depth_renderbuffer((width, height)))
        self.fbo.use()
        self.photos.use(0)
        self.depths.use(1)
        self.base.use(2)
        self.prog["photos"] = 0
        self.prog["depths"] = 1
        self.prog["splats"] = 2
        self.prog["count"] = self.n

    def render(self, pose, focal, base):
        rel = self.source.poses[:, :3, 3] - pose[:3, 3]
        forward = self.source.poses[:, :3, 2]
        # Include cameras facing the same area even if their optical axes differ.
        ahead = pose[:3, 2] * 3.0 - rel
        dist = np.linalg.norm(rel, axis=1)
        alignment = (forward * ahead).sum(1) / np.maximum(0.01, np.linalg.norm(ahead, axis=1))
        cost = dist + 3.0 * (1 - alignment)
        order = np.argsort(cost)
        ids = order[: self.n]
        fade = np.ones(len(ids))
        if self.n < len(order) and self.n > 1:
            edge = cost[order[self.n]]
            fade = np.clip((edge - cost[ids]) / max(0.01, edge * 0.22), 0, 1)
            fade[0] = 1
        cameras = np.zeros((32, 4, 4), "f")
        cameras[: self.n] = self.eye[ids].transpose(0, 2, 1)
        optics = np.zeros((32, 4), "f")
        f = self.source.focal[ids]
        optics[: self.n] = np.column_stack((f, f * self.source.w / self.source.h, ids, fade))
        pixels = base.tobytes()
        self.base.write(pixels)
        self.base.use(2)
        self.fbo.clear()
        self.output.write(pixels)
        self.prog["scale"].value = (2 * focal, 2 * focal * self.width / self.height)
        self.prog["eye"].write(np.linalg.inv(pose).T.astype("f").tobytes())
        self.prog["center"].value = tuple(pose[:3, 3])
        self.prog["optics"].write(optics.tobytes())
        self.prog["cameras"].write(cameras.tobytes())
        self.geometry.render()
        image = self.fbo.read(components=3)
        return np.frombuffer(image, np.uint8).reshape(base.shape)
