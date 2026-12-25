/*
 * Minimal EGL / OpenGL + GL_EXT_memory_object_fd / GL_EXT_semaphore_fd ABI
 * declarations for examples/vkshare_gl_demo.c (Linux).
 * Avoids build-time dependencies on GL/EGL headers; links libEGL.so.1 + libGL.so.1.
 */
#ifndef VKSHARE_EGL_GL_ABI_H
#define VKSHARE_EGL_GL_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* EGL types & constants */
typedef int32_t EGLint;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef void (*__eglMustCastToProperFunctionPointerType)(void);

#define EGL_FALSE 0u
#define EGL_TRUE 1u
#define EGL_DEFAULT_DISPLAY ((EGLDisplay)0)
#define EGL_NO_DISPLAY ((EGLDisplay)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_NONE 0x3038
#define EGL_SURFACE_TYPE 0x3033
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_API 0x30A2
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD

EGLDisplay eglGetDisplay(void *display_id);
EGLBoolean eglInitialize(EGLDisplay dpy, EGLint *major, EGLint *minor);
EGLBoolean eglTerminate(EGLDisplay dpy);
EGLBoolean eglBindAPI(EGLenum api);
EGLBoolean eglChooseConfig(EGLDisplay dpy, const EGLint *attrib_list,
                           EGLConfig *configs, EGLint config_size, EGLint *num_config);
EGLContext eglCreateContext(EGLDisplay dpy, EGLConfig config, EGLContext share_context,
                            const EGLint *attrib_list);
EGLBoolean eglDestroyContext(EGLDisplay dpy, EGLContext ctx);
EGLBoolean eglMakeCurrent(EGLDisplay dpy, EGLSurface draw, EGLSurface read, EGLContext ctx);
__eglMustCastToProperFunctionPointerType eglGetProcAddress(const char *procname);

typedef EGLDisplay (*PFNEGLGETPLATFORMDISPLAYEXTPROC)(EGLenum platform, void *native_display,
                                                      const EGLint *attrib_list);

/* OpenGL types & constants */
typedef unsigned int GLenum;
typedef unsigned char GLboolean;
typedef unsigned int GLbitfield;
typedef int GLint;
typedef unsigned int GLuint;
typedef int GLsizei;
typedef unsigned char GLubyte;
typedef intptr_t GLintptr;
typedef ptrdiff_t GLsizeiptr;
typedef uint64_t GLuint64;

#define GL_FALSE 0u
#define GL_TRUE 1u
#define GL_NO_ERROR 0u
#define GL_RENDERER 0x1F01u
#define GL_EXTENSIONS 0x1F03u
#define GL_NUM_EXTENSIONS 0x821Du
#define GL_NUM_DEVICE_UUIDS_EXT 0x9596u
#define GL_DEVICE_UUID_EXT 0x9597u
#define GL_UUID_SIZE_EXT 16u
#define GL_HANDLE_TYPE_OPAQUE_FD_EXT 0x9586u
#define GL_DEDICATED_MEMORY_OBJECT_EXT 0x9581u
#define GL_SHADER_STORAGE_BUFFER 0x90D2u
#define GL_DYNAMIC_STORAGE_BIT 0x0100u

GLenum glGetError(void);
const GLubyte *glGetString(GLenum name);
void glGetIntegerv(GLenum pname, GLint *data);
void glFlush(void);
void glFinish(void);
void glGenBuffers(GLsizei n, GLuint *buffers);
void glDeleteBuffers(GLsizei n, const GLuint *buffers);
void glBindBuffer(GLenum target, GLuint buffer);
void glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void *data);
void glGetBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, void *data);

typedef const GLubyte *(*PFNGLGETSTRINGIPROC)(GLenum name, GLuint index);
typedef void (*PFNGLGETUNSIGNEDBYTEI_VEXTPROC)(GLenum target, GLuint index, GLubyte *data);
typedef void (*PFNGLCREATEMEMORYOBJECTSEXTPROC)(GLsizei n, GLuint *memoryObjects);
typedef void (*PFNGLDELETEMEMORYOBJECTSEXTPROC)(GLsizei n, const GLuint *memoryObjects);
typedef void (*PFNGLMEMORYOBJECTPARAMETERIVEXTPROC)(GLuint memoryObject, GLenum pname, const GLint *params);
typedef void (*PFNGLIMPORTMEMORYFDEXTPROC)(GLuint memory, GLuint64 size, GLenum handleType, GLint fd);
typedef void (*PFNGLBUFFERSTORAGEMEMEXTPROC)(GLenum target, GLsizeiptr size, GLuint memory, GLuint64 offset);
typedef void (*PFNGLGENSEMAPHORESEXTPROC)(GLsizei n, GLuint *semaphores);
typedef void (*PFNGLDELETESEMAPHORESEXTPROC)(GLsizei n, const GLuint *semaphores);
typedef void (*PFNGLIMPORTSEMAPHOREFDEXTPROC)(GLuint semaphore, GLenum handleType, GLint fd);
typedef void (*PFNGLWAITSEMAPHOREEXTPROC)(GLuint semaphore, GLuint numBufferBarriers,
                                          const GLuint *buffers, GLuint numTextureBarriers,
                                          const GLuint *textures, const GLenum *srcLayouts);
typedef void (*PFNGLSIGNALSEMAPHOREEXTPROC)(GLuint semaphore, GLuint numBufferBarriers,
                                            const GLuint *buffers, GLuint numTextureBarriers,
                                            const GLuint *textures, const GLenum *dstLayouts);

#ifdef __cplusplus
}
#endif

#endif /* VKSHARE_EGL_GL_ABI_H */
