from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name="fused_Rt",
    packages=['fused_Rt'],
    ext_modules=[
        CUDAExtension(
            name="fused_Rt_cuda",
            sources=[
            "get_Rt.cu",])
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)