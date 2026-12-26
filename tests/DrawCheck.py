import sys
"""Headless one-draw integration check for the shader emitted by molang-shaders --write."""
import ctypes as C
import os
from pathlib import Path
os.environ.setdefault('EGL_PLATFORM','surfaceless')
os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
egl=C.CDLL('libEGL.so.1')
gl=C.CDLL('libGL.so.1')
P=C.c_void_p
I=C.c_int
S=C.c_char_p
def fn(lib,name,out,*args):
 f=getattr(lib,name);f.restype=out;f.argtypes=args;return f
def attrs(*a):return (I*(len(a)+1))(*a,0x3038)
display=fn(egl,'eglGetDisplay',P,P)(None)
assert fn(egl,'eglInitialize',I,P,P,P)(display,None,None)
assert egl.eglBindAPI(0x30A2)
config=P()
n=I()
assert fn(egl,'eglChooseConfig',I,P,P,P,I,P)(display,attrs(0x3033,1,0x3040,8,0x3024,8,0x3023,8,0x3022,8,0x3021,8),C.byref(config),1,C.byref(n)) and n.value
surface=fn(egl,'eglCreatePbufferSurface',P,P,P,P)(display,config,attrs(0x3057,4,0x3056,4))
ctx=fn(egl,'eglCreateContext',P,P,P,P,P)(display,config,None,attrs(0x3098,4,0x30FB,5))
assert fn(egl,'eglMakeCurrent',I,P,P,P,P)(display,surface,surface,ctx)
print(fn(gl,'glGetString',S,I)(0x1f01))
program=gl.glCreateProgram()
for kind,code in [(0x8B31,Path(sys.argv[1] if len(sys.argv)>1 else 'draw.vert').read_bytes()),(0x8B30,b'#version 450\nlayout(location=0) in vec4 color; layout(location=0) out vec4 result; void main(){result=0.5*color;}')]:
 shader=gl.glCreateShader(kind)
 gl.glShaderSource(shader,1,C.byref(S(code)),None)
 gl.glCompileShader(shader)
 ok=I();log=C.create_string_buffer(8192)
 gl.glGetShaderiv(shader,0x8B81,C.byref(ok))
 gl.glGetShaderInfoLog(shader,len(log),None,log)
 assert ok.value,log.value
 gl.glAttachShader(program,shader)
gl.glLinkProgram(program)
gl.glGetProgramiv(program,0x8b82,C.byref(ok))
gl.glGetProgramInfoLog(program,len(log),None,log)
assert ok.value,log.value
gl.glUseProgram(program)
vao=I();gl.glGenVertexArrays(1,C.byref(vao));gl.glBindVertexArray(vao)
gl.glViewport(0,0,4,4)
gl.glClear(0x4000)
gl.glVertexAttrib2f(0,C.c_float(.25),C.c_float(.5))
gl.glDrawArrays(0,0,1)
# Only the test harness reads a pixel, never the MoLang runtime.
pixels=(C.c_ubyte*64)()
gl.glReadPixels(0,0,4,4,0x1908,0x1401,pixels)
assert gl.glGetError()==0
colors=[list(pixels[k:k+4]) for k in range(0,64,4) if pixels[k+3]]
assert len(colors)==1 and all(abs(a-b)<=1 for a,b in zip(colors[0],[191,128,191,64])),colors
print('one point, RGBA',colors[0])
