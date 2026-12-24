**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-171717?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-171717?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-171717?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-171717?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-171717?style=flat-square)


# VTool 6.5.1.0

> स्मार्ट मल्टी-साइट वीडियो व इमेज सर्च, समझाया जा सकने वाला रैंकिंग और डाउनलोड — लोकल-फ़र्स्ट, प्राइवेसी का सम्मान।

## VTool क्या है?

VTool कई सार्वजनिक वीडियो/इमेज स्रोतों में एक साथ खोजता है, मिले परिणामों को पारदर्शी स्कोरिंग इंजनों (stable + beta) से क्रम देता है, RL/DRL/PPO एजेंटों से आपके फ़ीडबैक से सीखता है, OpenCV/YOLO विज़न से थंबनेल का विश्लेषण करता है (केवल वस्तुएँ और दृश्य संदर्भ), और जिन मीडिया के अधिकार आपके पास हैं उन्हें डाउनलोड करता है — जहाँ स्रोत सच में दे वहाँ सत्यापित 8K बीटा तक।

## फ़ीचर

- मल्टी-साइट सर्च (YouTube, Dailymotion, Internet Archive, Wikimedia Commons, SoundCloud आदि yt-dlp/सार्वजनिक API से)
- समझाया जा सकने वाला रैंकिंग: BM25, हैशिंग एम्बेडिंग, क्रॉस-फ़ीचर, सिग्मॉइड कैलिब्रेशन, UCB एक्सप्लोरेशन — हर स्कोर का ब्रेकडाउन
- **6.5.1.0 डायनामिक विज़न वेट**: विश्लेषित थंबनेल अधिक मायने रखते हैं (0.12 तक), बिना विश्लेषण वाले अब स्कोर को शून्य की ओर नहीं खींचते
- **6.5.1.0 A/B लॉगिंग**: stable-vs-beta तुलना स्थानीय रूप से दर्ज (क्वेरी हैश की हुई) ताकि वेट असली फ़ीडबैक पर कैलिब्रेट हों
- RL/DRL/PPO एजेंट और प्रोवाइडर वेटिंग जो क्लिक, स्किप और डाउनलोड से सीखते हैं
- रिवर्स इमेज/फ़्रेम सर्च, Lens-शैली विषय सर्च, पिक्सेल विश्लेषण के साथ इमेज सर्च
- वेब UI, CLI, स्थानीय HTTP API, TypeScript फ़्रंटएंड, Electron शेल, Windows इंस्टॉलर (डिफ़ॉल्ट `C:\VTool`, PATH में जुड़ता है)

## इंस्टॉल

Windows: Releases से `VTool-Setup-6.5.1.0.exe` चलाएँ (डिफ़ॉल्ट `C:\VTool` में इंस्टॉल और PATH रजिस्टर, ताकि `vtool` हर टर्मिनल में चले)। सोर्स से: Python 3.11+, फिर:

```bash
pip install -r requirements.txt
python -m vtool --help
```

## उपयोग

`vtool search "query"` · सभी कमांड के लिए `vtool --help` · वेब UI और API CLI से शुरू होते हैं। हर परिणाम का स्कोर (ब्रेकडाउन) देखा जा सकता है और इंजनों की A/B तुलना होती है।

## सीमाएँ और ईमानदारी

- केवल वही सामग्री डाउनलोड करें जिसके अधिकार आपके पास हों; प्लेटफ़ॉर्म शर्तों और कॉपीराइट का सम्मान करें। VTool DRM या पेवॉल नहीं तोड़ता।
- विज़न सामान्य वस्तुएँ, दृश्य संदर्भ और चेहरे की *उपस्थिति* ही पहचानता है — **कोई फ़ेशियल रिकग्निशन नहीं, कोई व्यक्ति-पहचान नहीं**।
- हैशिंग एम्बेडिंग शब्द-आधारित हैं, सिमेंटिक मॉडल नहीं; beta वेट हाथ से तय हैं जब तक A/B लॉग उन्हें कैलिब्रेट न करें।
- 8K बीटा है और असली स्ट्रीम से सत्यापित होता है; स्रोत कम दे तो VTool चुपचाप अपस्केल करने के बजाय बता देता है।
- कुछ प्रोवाइडर yt-dlp और सार्वजनिक API पर निर्भर हैं और साइट बदलने पर टूट सकते हैं।

## लाइसेंस

MIT — [LICENSE](LICENSE) देखें। संस्करण **6.5.1.0** (एकमात्र स्रोत: `vtool/version.py`)। [README.md](README.md) पर वापस।
