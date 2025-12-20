import os
import platform
import subprocess


def cpu_cache_details():
    system = platform.system().lower()

    if system == "linux":
        base = "/sys/devices/system/cpu/cpu0/cache"
        caches = []
        try:
            for idx in sorted(os.listdir(base)):
                p = os.path.join(base, idx)
                if not os.path.isdir(p):
                    continue
                def readf(name):
                    try:
                        return open(os.path.join(p, name), "r").read().strip()
                    except Exception:
                        return None
                caches.append({
                    "level": readf("level"),
                    "type": readf("type"),
                    "size": readf("size"),
                    "ways_of_associativity": readf("ways_of_associativity"),
                    "coherency_line_size": readf("coherency_line_size"),
                })
            return {"source": "linux_sysfs", "caches": caches}
        except Exception as e:
            return {"source": "linux_sysfs", "error": str(e)}

    if system == "darwin":
        def run(cmd):
            p = subprocess.run(cmd, capture_output=True, text=True)
            return (p.stdout or "").strip()
        # macOS common keys
        return {
            "source": "macos_sysctl",
            "l1d_cache_bytes": run(["sysctl", "-n", "hw.l1dcachesize"]),
            "l1i_cache_bytes": run(["sysctl", "-n", "hw.l1icachesize"]),
            "l2_cache_bytes": run(["sysctl", "-n", "hw.l2cachesize"]),
            "l3_cache_bytes": run(["sysctl", "-n", "hw.l3cachesize"]),
        }

    if system == "windows":
        # Best-effort via PowerShell
        ps = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Processor | "
            "Select-Object Name,L2CacheSize,L3CacheSize,NumberOfCores,NumberOfLogicalProcessors | "
            "ConvertTo-Json"
        ]
        p = subprocess.run(ps, capture_output=True, text=True)
        raw = (p.stdout or p.stderr or "").strip()
        return {"source": "windows_cim", "raw": raw, "note": "L2/L3 in KB; L1 often not provided."}

    return {"source": "unknown"}
