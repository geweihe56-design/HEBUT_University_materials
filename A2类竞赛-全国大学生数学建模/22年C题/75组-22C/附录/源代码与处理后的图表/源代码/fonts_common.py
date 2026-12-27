import os
from matplotlib import font_manager, pyplot as plt

# 字体缓存目录：与本脚本同级的 ../字体/（持久化，随项目保存）
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '字体')
_SC_REG = os.path.join(_FONT_DIR, 'NotoSansCJKsc-Regular.otf')
_SC_BOLD = os.path.join(_FONT_DIR, 'NotoSansCJKsc-Bold.otf')

_LIB_REG = '/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf'
_LIB_BOLD = '/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf'
_DROID = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
_TTC_REG = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
_TTC_BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'


def _extract_sc_faces():
    if os.path.exists(_SC_REG) and os.path.exists(_SC_BOLD):
        return
    os.makedirs(_FONT_DIR, exist_ok=True)
    try:
        from fontTools.ttLib import TTCollection
    except ImportError:
        return
    for ttc_path, out_path in [(_TTC_REG, _SC_REG), (_TTC_BOLD, _SC_BOLD)]:
        if os.path.exists(out_path):
            continue
        try:
            tc = TTCollection(ttc_path)
            tc.fonts[2].save(out_path)
        except Exception:
            pass

_done = False

def setup_fonts():
    global _done
    if _done:
        return
    _extract_sc_faces()

    cjk_reg = _SC_REG if os.path.exists(_SC_REG) else _TTC_REG
    cjk_bold = _SC_BOLD if os.path.exists(_SC_BOLD) else _TTC_BOLD
    for f in (cjk_reg, cjk_bold, _LIB_REG, _LIB_BOLD):
        try:
            font_manager.fontManager.addfont(f)
        except Exception:
            pass
    if os.path.exists(_DROID):
        try:
            font_manager.fontManager.addfont(_DROID)
        except Exception:
            pass

    plt.rcParams["font.family"] = ["Liberation Serif", "Droid Sans Fallback","Noto Sans CJK SC"]
    plt.rcParams["font.sans-serif"] = ["Droid Sans Fallback", "Noto Sans CJK SC"]
    plt.rcParams["font.serif"] = ["Liberation Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"                        # 公式衬线
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["text.antialiased"] = True
    _done = True