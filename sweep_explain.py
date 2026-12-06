"""Plain-language (Hebrew) explanation of a param_sweep.py experiment, from its sweep_metrics.csv.

Used by recon.ipynb (cell S5):
    from sweep_explain import explain_html
    display(HTML(explain_html('spokes', '<slice folder>/spokes/sweep_metrics.csv')))

The rules are simple heuristics on the metrics; they summarise the table, they don't replace
looking at sweep_frames.png and sweep_curves.png.
"""
import math
import re

import pandas as pd

FLICKER_OK = 0.03     # flicker before the injection below 3% of the signal = small
CONVERGED = 0.02      # relative difference below 2% = converged / no real change
SAME = 1e-4           # metrics this close = identical result

KEY_RE = re.compile(r'spf(\d+)_lam([^_]+)_it(\d+)_rho([^_]+)_(TV|LLR)(.*)')


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x


def _pct(x):
    return '—' if math.isnan(x) else f'{x * 100:.1f}%'


def _parse(df):
    rows = []
    for _, r in df.iterrows():
        m = KEY_RE.match(str(r['key']))
        spf, lam, it, rho, regu, rest = m.groups() if m else (0, 'nan', 0, 'nan', '', '')
        if regu == 'TV':
            regu_name = 'TV בזמן ובמרחב' if '-2' in rest else 'TV בזמן'
        else:
            regu_name = 'LLR'
        rows.append(dict(spf=int(spf), lam=float(lam), it=int(it), rho=float(rho), regu=regu_name,
                         frame=_num(r.get('frame_sec')), flicker=_num(r.get('baseline_cv')),
                         peak=_num(r.get('peak_enh')), t_half=_num(r.get('t_half')),
                         tcv=_num(r.get('temporal_cv')), bg=_num(r.get('bg_ratio')),
                         diff=_num(r.get('diff_vs_last')), sec=_num(r.get('seconds'))))
    return rows


def _noise(rows):
    """Flicker before the injection when it exists for every config, otherwise streaks in air."""
    if all(not math.isnan(r['flicker']) for r in rows):
        return 'flicker', 'הרעד לפני ההזרקה', 'רעד'
    if all(not math.isnan(r['bg']) for r in rows):
        return 'bg', 'הפסים באוויר', 'פסים'
    return None, None, None


# ---------------------------------------------------------------------------------------------
def _spokes(rows):
    rows = sorted(rows, key=lambda r: r['spf'])
    a, b = rows[0], rows[-1]
    out = [f"בניסוי הזה משתנה רק מספר ה-spokes לפריים ({', '.join(str(r['spf']) for r in rows)}), "
           f"ו-λ={a['lam']:g} קבוע. פחות spokes = פריים קצר יותר (רזולוציה טובה יותר בזמן) אבל פחות נתונים בכל פריים (יותר פסים)."]
    out.append(f"אורך פריים: מ-{a['frame']:.1f} שניות ({a['spf']} spokes) עד {b['frame']:.1f} שניות ({b['spf']} spokes).")

    d = b['t_half'] - a['t_half']
    if not math.isnan(d) and d > 3:
        out.append(f"חצי-העלייה נמדדת ב-{a['t_half']:.0f} שניות עם {a['spf']} spokes אבל ב-{b['t_half']:.0f} שניות עם {b['spf']}: "
                   f"איחור של {d:.0f} שניות. זה לא שינוי בגוף אלא <b>מריחה בזמן</b>: פריים ארוך מערבב רגעים לפני העלייה ואחריה.")
    elif not math.isnan(d):
        out.append("חצי-העלייה כמעט לא זזה בין ההגדרות, כלומר התזמון נשמר גם בפריימים ארוכים.")

    peaks = [r['peak'] for r in rows]
    if max(peaks) - b['peak'] > 0.03:
        out.append(f"העלייה המקסימלית: עד {_pct(max(peaks))} עם פריימים קצרים, ו-{_pct(b['peak'])} עם {b['spf']} spokes. "
                   "פריים ארוך ממצע את השיא עם רגעים שבהם האות עוד לא עלה.")

    fl = [r for r in rows if not math.isnan(r['flicker'])]
    if fl:
        worst = max(fl, key=lambda r: r['flicker'])
        if worst['flicker'] < FLICKER_OK:
            out.append(f"הרעד לפני ההזרקה קטן בכל ההגדרות שאפשר למדוד (לכל היותר {_pct(worst['flicker'])}, ב-{worst['spf']} spokes), "
                       f"לעומת עלייה של כ-{_pct(max(peaks))}: הפסים והרעש לא מסתירים את האות.")
        else:
            out.append(f"עם {worst['spf']} spokes יש רעד של {_pct(worst['flicker'])} לפני ההזרקה, וזה כבר משמעותי: "
                       "עם מעט spokes כדאי λ גדול יותר (ראי ניסוי lamda).")
        missing = [str(r['spf']) for r in rows if math.isnan(r['flicker'])]
        if missing:
            out.append(f"ב-{', '.join(missing)} spokes אין שני פריימים שלמים לפני ההזרקה, אז אי אפשר למדוד שם רעד (—).")

    if all(not math.isnan(r['bg']) for r in rows):
        out.append(f"פסים באוויר: {_pct(a['bg'])} עם {a['spf']} spokes ו-{_pct(b['bg'])} עם {b['spf']}. "
                   + ("יותר spokes = פחות ארטיפקטים." if a['bg'] > b['bg'] else "ההבדל קטן."))

    ok = [r for r in rows if not math.isnan(r['flicker']) and r['flicker'] < FLICKER_OK]
    if ok and all(not math.isnan(r['bg']) for r in rows):
        min_bg = min(r['bg'] for r in rows)
        ok = [r for r in ok if r['bg'] <= 1.5 * min_bg]
    if ok:
        best = min(ok, key=lambda r: r['frame'])
        names = ', '.join(str(r['spf']) for r in ok)
        out.append(f"<b>המלצה:</b> ההגדרות עם רעד קטן ופסים סבירים: {names} spokes. הכי מהירה ביניהן היא "
                   f"<b>{best['spf']} spokes ({best['frame']:.1f} שניות לפריים)</b>, שנותנת את התזמון הכי מדויק של העלייה.")
    return out


def _lamda(rows, regu_note=''):
    rows = sorted(rows, key=lambda r: r['lam'])
    key, label, short = _noise(rows)
    spf = rows[0]['spf']
    out = [f"בניסוי הזה משתנה רק λ (חוזק הרגולריזציה){regu_note}, עם {spf} spokes לפריים "
           f"({rows[0]['frame']:.1f} שניות). λ קטן מדי: רעש ופסים. λ גדול מדי: העקומה נשטחת או נראית כמו מדרגות."]

    same = [(p, q) for p, q in zip(rows, rows[1:])
            if abs(p['peak'] - q['peak']) < SAME and abs(p['tcv'] - q['tcv']) < SAME]
    for p, q in same:
        out.append(f"λ={p['lam']:g} ו-λ={q['lam']:g} נותנים <b>תוצאה זהה</b>: הרגולריזציה ברוויה "
                   f"(λ/ρ גדול מכל השינויים בין פריימים), אז λ גדול עוד יותר לא משנה כלום.")

    if key:
        lo, hi = rows[0], rows[-1]
        best_noise = min(rows, key=lambda r: r[key])
        out.append(f"{label}: {_pct(lo[key])} ב-λ={lo['lam']:g}, ו-{_pct(best_noise[key])} במינימום (λ={best_noise['lam']:g}).")

    max_peak = max(r['peak'] for r in rows)
    flat = [r for r in rows if r['peak'] < 0.9 * max_peak]
    if flat:
        f0 = flat[0]
        out.append(f"מ-λ={f0['lam']:g} העלייה המקסימלית יורדת ל-{_pct(f0['peak'])} (לעומת {_pct(max_peak)}): "
                   "<b>החלקת יתר</b>, הרגולריזציה מוחקת חלק מהשינוי האמיתי בזמן.")
    else:
        out.append(f"העלייה המקסימלית נשמרת בכל הטווח (בין {_pct(min(r['peak'] for r in rows))} ל-{_pct(max_peak)}): "
                   "אין סימן להחלקת יתר בערכים שנבדקו.")

    good = [r for r in rows if r['peak'] >= 0.95 * max_peak]
    if key and good:
        best = min(good, key=lambda r: (r[key], -r['lam']))
        out.append(f"<b>המלצה:</b> λ={best['lam']:g}: הכי מעט {short} מבין ההגדרות שעדיין שומרות על העלייה "
                   "(לפחות 95% מהשיא). בדקי בעקומות שהיא חלקה בלי מדרגות.")
    return out


def _iters(rows):
    rows = sorted(rows, key=lambda r: r['it'])
    last = rows[-1]
    out = [f"בניסוי הזה משתנה רק מספר האיטרציות ({', '.join(str(r['it']) for r in rows)}). "
           f"diff_vs_last = כמה כל תוצאה שונה מהתוצאה של {last['it']} איטרציות. אם הוא קטן, הפותר כבר התכנס."]
    for r in rows[:-1]:
        verdict = 'כמעט זהה' if r['diff'] < CONVERGED else 'עדיין שונה'
        out.append(f"{r['it']} איטרציות: שונה ב-{_pct(r['diff'])} ({verdict}), זמן {r['sec']:.0f} שניות.")
    prev = rows[-2] if len(rows) > 1 else None
    if prev is not None:
        if prev['diff'] < CONVERGED:
            out.append(f"בין {prev['it']} ל-{last['it']} איטרציות כמעט אין הבדל: <b>יש התכנסות</b>.")
        else:
            out.append(f"גם בין {prev['it']} ל-{last['it']} איטרציות יש הבדל של {_pct(prev['diff'])}: "
                       "<b>הפותר עוד לא התכנס</b>, ומה שרואים תלוי גם בנקודת העצירה ולא רק ב-λ.")
    ten = next((r for r in rows if r['it'] == 10), None)
    if ten is not None and ten is not last:
        if ten['diff'] < CONVERGED:
            out.append("<b>מסקנה:</b> 10 איטרציות (ההגדרה של השחזור הראשי) מספיקות.")
        else:
            enough = next((r for r in rows if r['diff'] < CONVERGED), last)
            out.append(f"<b>מסקנה:</b> 10 איטרציות עוצרות מוקדם (הבדל של {_pct(ten['diff'])}). "
                       f"כדאי לפחות {enough['it']} איטרציות כשמשווים פרמטרים.")
    return out


def _rho(rows):
    rows = sorted(rows, key=lambda r: r['rho'])
    others = [r for r in rows if not math.isnan(r['diff']) and r['diff'] > 0]
    worst = max((r['diff'] for r in others), default=0)
    rhos = ', '.join(format(r['rho'], 'g') for r in rows)
    out = [f"בניסוי הזה משתנה רק ρ, פרמטר פנימי של הפותר ADMM ({rhos}), "
           f"עם {rows[0]['it']} איטרציות. בתיאוריה ρ משנה רק את מהירות ההתכנסות, לא את התשובה הסופית."]
    if worst < CONVERGED:
        out.append(f"ההבדל הגדול ביותר בין התוצאות הוא {_pct(worst)}: <b>ρ כמעט לא משנה</b>, כלומר הפותר התכנס ואפשר לסמוך על התוצאות.")
    else:
        out.append(f"ההבדל בין התוצאות מגיע ל-{_pct(worst)}: <b>ρ משנה את התוצאה</b>, סימן שהפותר עוד לא התכנס ב-{rows[0]['it']} איטרציות. "
                   "לכן גם השוואות של λ ב-10 איטרציות מושפעות מ-ρ ומנקודת העצירה.")
    return out


LEGEND = ("<b>המדדים:</b> רעד לפני ההזרקה (baseline_cv) = כמה האות בריבוע זז כשהוא אמור להיות שטוח; "
          "עלייה מקסימלית (peak_enh) = בכמה האות עלה אחרי חומר הניגוד; חצי-עלייה (t_half) = מתי העלייה הגיעה לחצי; "
          "פסים באוויר (bg_ratio) = ארטיפקטים מחוץ לגוף; diff_vs_last = הבדל מהשורה האחרונה בטבלה.")


def explain(name, csv_path):
    rows = _parse(pd.read_csv(csv_path))
    if not rows:
        return ['אין תוצאות בניסוי הזה.']
    if name == 'spokes':
        out = _spokes(rows)
    elif name.startswith('lamda'):
        out = _lamda(rows)
    elif name == 'iters':
        out = _iters(rows)
    elif name == 'rho':
        out = _rho(rows)
    elif name.startswith('regu'):
        regu = rows[0]['regu']
        out = _lamda(rows, regu_note=f", עם רגולריזציה מסוג {regu} (סקאלת λ שונה לכל סוג, אז משווים בתוך הסוג)")
    else:
        out = []
    return out + [LEGEND]


def explain_html(name, csv_path):
    items = ''.join(f'<li style="margin-bottom:6px">{s}</li>' for s in explain(name, csv_path))
    return (f'<div dir="rtl" style="text-align:right;font-size:15px;line-height:1.6">'
            f'<h3 style="margin:4px 0">מה רואים בניסוי {name}</h3><ul>{items}</ul></div>')


if __name__ == '__main__':
    import sys
    for line in explain(sys.argv[1], sys.argv[2]):
        print('-', re.sub('<[^>]+>', '', line))
