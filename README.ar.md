**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-7c5cff?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-4FC08D?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-646CFF?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)


# VTool 6.5.1.0

> بحث ذكي متعدد المواقع عن الفيديو والصور، ترتيب قابل للشرح وتنزيل — محلي أولاً ويحترم الخصوصية.

## ما هو VTool؟

يبحث VTool في عدة مصادر عامة للفيديو والصور في وقت واحد، ويرتّب النتائج المدمجة بمحركات تقييم شفافة (stable + beta)، ويتعلم من ملاحظاتك بوكلاء RL/DRL/PPO، ويحلّل الصور المصغّرة برؤية OpenCV/YOLO (أجسام وسياق المشهد فقط)، وينزّل الوسائط التي تملك حقوقها، حتى 8K تجريبي موثّق حيث توفره المصدر فعلاً.

## المزايا

- بحث متعدد المواقع (YouTube وDailymotion وInternet Archive وWikimedia Commons وSoundCloud وغيرها عبر yt-dlp وواجهات عامة)
- ترتيب قابل للشرح: BM25 وتضمينات hashing وcross-features ومعايرة sigmoid واستكشاف UCB — لكل نتيجة تفصيل كامل
- **6.5.1.0 وزن رؤية ديناميكي**: الصور المصغّرة المحلّلة تزن أكثر (حتى 0.12)، وغير المحلّلة لم تعد تسحب النتيجة نحو الصفر
- **6.5.1.0 تسجيل A/B**: مقارنات stable مقابل beta تُحفظ محلياً (الاستعلام مُجزّأ) لمعايرة الأوزان على ملاحظات حقيقية
- وكلاء RL/DRL/PPO وترجيح مزوّدين يتعلّمون من النقرات والتخطي والتنزيلات
- بحث عكسي بالصورة/الإطار، بحث عن الموضوع بأسلوب Lens، بحث صور مع تحليل بكسل
- واجهة ويب وCLI وواجهة HTTP محلية وواجهة TypeScript وElectron ومثبّت Windows (افتراضياً `C:\VTool` ويُضاف إلى PATH)

## التثبيت

Windows: شغّل `VTool-Setup-6.5.1.0.exe` من Releases (يثبّت في `C:\VTool` افتراضياً ويسجّل PATH فيعمل `vtool` في أي طرفية). من المصدر: Python 3.11+ ثم:

```bash
pip install -r requirements.txt
python -m vtool --help
```

## الاستخدام

`vtool search "query"` · `vtool --help` لكل الأوامر · واجهة الويب والـAPI تبدآن من CLI. يمكن فحص النتائج لكل عنصر ومقارنة المحركات A/B.

## الحدود والصدق

- نزّل فقط المحتوى الذي تملك حقوقه؛ احترم شروط المنصات وحقوق النشر. لا يتجاوز VTool حماية DRM أو جدران الدفع.
- الرؤية تكشف أجساماً عامة وسياق مشهد و*وجود* وجوه فقط — **لا تعرّف على الوجوه ولا تحديد هوية أشخاص**.
- تضمينات hashing معجمية وليست نماذج دلالية؛ أوزان beta يدوية حتى تعايرها سجلات A/B.
- 8K تجريبي ويُتحقق منه من البث الحقيقي؛ إن قدّم مصدر أقل، يقول VTool ذلك بدل التكبير الصامت.
- بعض المزوّدين يعتمدون على yt-dlp وواجهات عامة وقد يتعطّلون عند تغيّر المواقع.

## الترخيص

MIT — انظر [LICENSE](LICENSE). الإصدار **6.5.1.0** (مصدر وحيد: `vtool/version.py`). عودة إلى [README.md](README.md).
