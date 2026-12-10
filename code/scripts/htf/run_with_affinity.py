import sys, ctypes, subprocess
mask = int(sys.argv[1], 0)
k32 = ctypes.WinDLL("kernel32")
k32.GetCurrentProcess.restype = ctypes.c_void_p
k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask):
    sys.exit("SetProcessAffinityMask failed")
print("launcher affinity set to %s; children inherit it" % hex(mask), flush=True)
sys.exit(subprocess.call(sys.argv[2:]))
