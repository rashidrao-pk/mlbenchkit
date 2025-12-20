import platform
import subprocess


def _run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out = (p.stdout or "").strip()
        err = (p.stderr or "").strip()
        return out if out else err
    except Exception as e:
        return f"ERROR: {e}"


def memory_hardware_details():
    """
    Best-effort memory hardware info.
    Returns dict with fields possibly 'N/A' depending on OS permissions/tools.
    """
    system = platform.system().lower()

    if system == "windows":
        # PowerShell is the most reliable modern approach.
        # Note: may still be blocked by policy on some systems.
        ps = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_PhysicalMemory | "
            "Select-Object Manufacturer,PartNumber,Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType,FormFactor | "
            "ConvertTo-Json"
        ]
        return {
            "source": "windows_cim",
            "raw": _run(ps),
            "note": "Parse JSON to extract RAM stick count, speeds, memory type (SMBIOSMemoryType)."
        }

    if system == "darwin":
        # macOS
        # Apple Silicon often reports unified memory; slot info may be unavailable.
        return {
            "source": "macos_system_profiler",
            "raw": _run(["system_profiler", "SPMemoryDataType"]),
            "note": "Apple Silicon usually reports unified memory; DIMM slots may not exist."
        }

    if system == "linux":
        # dmidecode often requires sudo
        return {
            "source": "linux_dmidecode",
            "raw": _run(["bash", "-lc", "dmidecode -t memory 2>/dev/null | head -n 200"]),
            "note": "Full DMIDecode output requires root (sudo)."
        }

    return {"source": "unknown", "raw": None, "note": "Unsupported OS"}
