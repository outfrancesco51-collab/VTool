"""Rilevamento avanzato delle parole chiave e ricerca approfondita.

Analizza una query libera (es. ``"Lyon among us"``, ``"video-gattini"``,
``"minecraft ep 3 4k"``) e ne ricava struttura utile alla ricerca:

- normalizzazione (accenti, trattini/underscore, camelCase, punteggiatura);
- tokenizzazione con stopword IT/EN e stemming leggero IT/EN;
- sinonimi e traduzioni IT<->EN (gattini/kittens/cats, cane/dog, ...);
- entita': giochi/franchise noti, citta'/luoghi, persona/canale candidata;
- intenti: episodio/parte/stagione (ep 3, parte 2, s01e02), anno,
  qualita' (4k, hd), lingua, tipo contenuto (tutorial, gameplay, ...);
- correzione typo con edit distance contro un vocabolario noto;
- espansione in varianti pesate e piano di ricerca approfondita
  multi-pass con fusione reciprocal rank fusion (RRF).

Tutto stdlib, nessuna rete: le funzioni sono pure e testabili offline.
I dizionari sono estendibili: aggiungi voci a ``SYNONYM_GROUPS``,
``GAMES``, ``CITIES`` e ``CONTENT_TYPES``.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field

# ----------------------------------------------------------------------
# Dizionari (estendibili)
# ----------------------------------------------------------------------
STOPWORDS = {
    # Italiano
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "a",
    "da", "in", "con", "su", "per", "tra", "fra", "e", "o", "che",
    "del", "della", "dei", "delle", "al", "alla", "nel", "nella",
    "come", "dove", "quando", "chi", "cosa", "questo", "quello",
    # English
    "the", "a", "an", "of", "to", "in", "on", "for", "with", "and",
    "or", "is", "are", "how", "what", "where", "when", "who", "this",
    "that", "my", "your", "me", "it", "at", "by", "from",
}

# Gruppi di sinonimi/traduzioni: ogni gruppo e' intercambiabile in
# espansione. La prima voce e' la forma canonica preferita in inglese
# quando il gruppo e' bilingue (i siti indicizzano meglio in EN).
SYNONYM_GROUPS = [
    ("kittens", "kitten", "cats", "cat", "gattini", "gattino", "gatti",
     "gatto", "mici", "micio"),
    ("dogs", "dog", "puppy", "puppies", "cani", "cane", "cuccioli",
     "cucciolo"),
    ("city", "citta", "town", "paese"),
    ("game", "gioco", "giochi", "gaming"),
    ("song", "canzone", "canzoni", "music", "musica", "musicale"),
    ("movie", "film", "pellicola"),
    ("funny", "divertente", "divertenti", "buffo", "ridere"),
    ("cute", "carino", "carini", "tenero", "adorabile"),
    ("baby", "bambino", "bambini", "bebe", "neonato"),
    ("car", "cars", "auto", "macchina", "automobile", "macchine"),
    ("truck", "trucks", "camion", "tir", "autocarro"),
    ("train", "trains", "treno", "treni", "ferrovia"),
    ("plane", "airplane", "aereo", "aerei"),
    ("food", "cibo", "cucina", "ricetta", "ricette", "recipe"),
    ("travel", "viaggio", "viaggi", "trip", "vacanza", "holiday"),
    ("nature", "natura", "animali", "animals", "animal"),
    ("dance", "ballo", "danza", "ballare"),
    ("soccer", "football", "calcio", "pallone"),
    ("goal", "gol", "goal"),
    ("news", "notizie", "telegiornale", "cronaca"),
    ("history", "storia", "storico"),
    ("science", "scienza", "scientifico"),
    ("space", "spazio", "astronomia", "astronomy"),
    ("ocean", "oceano", "mare", "sea"),
    ("mountain", "montagna", "montagne", "alpi", "alps"),
    ("kids", "bambini", "children", "ragazzi"),
    ("best", "migliore", "migliori", "top"),
    ("new", "nuovo", "nuova", "nuovi"),
    ("old", "vecchio", "vecchia", "vintage"),
    ("live", "diretta", "streaming", "stream"),
    ("tutorial", "guida", "guide", "come", "howto"),
    ("review", "recensione", "recensioni", "prova"),
    ("challenge", "sfida", "sfide"),
    ("prank", "scherzo", "scherzi"),
    ("magic", "magia", "trucco", "trucchi", "trick"),
    ("drawing", "disegno", "disegnare", "draw"),
    ("cooking", "cucinare", "chef"),
    ("workout", "allenamento", "fitness", "palestra", "gym"),
    ("fishing", "pesca", "pescare"),
    ("hunting", "caccia"),
    ("farming", "agricoltura", "fattoria", "farm"),
    ("racing", "corsa", "corse", "race", "gara"),
    ("crash", "incidente", "incidenti", "scontro"),
    ("police", "polizia", "carabinieri"),
    ("fire", "fuoco", "incendio", "pompieri", "firefighters"),
    ("snow", "neve", "nevicata"),
    ("rain", "pioggia", "temporale", "storm"),
    ("sunset", "tramonto"),
    ("drone", "droni", "aerial", "aereo"),
    ("castle", "castello", "castelli"),
    ("island", "isola", "isole"),
    ("beach", "spiaggia", "spiagge"),
    ("winter", "inverno", "invernale"),
    ("summer", "estate", "estivo", "estiva"),
    ("christmas", "natale", "natalizio"),
    ("halloween", "zucca", "pumpkin"),
    ("wedding", "matrimonio", "sposi"),
    ("birthday", "compleanno"),
    ("school", "scuola", "scolastico"),
    ("university", "universita", "ateneo"),
    ("hospital", "ospedale", "medico", "doctor"),
    ("airport", "aeroporto", "aeroporti"),
    ("station", "stazione", "stazioni"),
    ("bridge", "ponte", "ponti"),
    ("river", "fiume", "fiumi"),
    ("lake", "lago", "laghi"),
    ("forest", "foresta", "bosco", "woods"),
    ("desert", "deserto"),
    ("volcano", "vulcano", "vulcani"),
    ("earthquake", "terremoto", "sisma"),
    ("robot", "robotica", "robots"),
    ("computer", "pc", "informatica"),
    ("phone", "telefono", "smartphone", "cellulare"),
    ("camera", "fotocamera", "fotografia", "photography"),
    ("guitar", "chitarra"),
    ("piano", "pianoforte"),
    ("violin", "violino"),
    ("horse", "horses", "cavallo", "cavalli"),
    ("bird", "birds", "uccello", "uccelli"),
    ("fish", "pesce", "pesci"),
    ("bear", "orso", "orsi"),
    ("wolf", "lupo", "lupi"),
    ("lion", "leone", "leoni"),
    ("elephant", "elefante", "elefanti"),
    ("monkey", "scimmia", "scimmie"),
    ("snake", "serpente", "serpenti"),
    ("shark", "squalo", "squali"),
    ("whale", "balena", "balene"),
    ("penguin", "pinguino", "pinguini"),
    ("owl", "gufo", "gufi", "civetta"),
]

SYNONYMS: dict[str, list[str]] = {}
for _group in SYNONYM_GROUPS:
    for _word in _group:
        SYNONYMS[_word] = [w for w in _group if w != _word]

# Giochi / franchise: alias normalizzato -> nome canonico.
GAMES = {
    "among us": "Among Us", "amongus": "Among Us",
    "minecraft": "Minecraft", "fortnite": "Fortnite",
    "euro truck simulator 2": "Euro Truck Simulator 2",
    "euro truck simulator": "Euro Truck Simulator 2",
    "ets2": "Euro Truck Simulator 2", "ets 2": "Euro Truck Simulator 2",
    "american truck simulator": "American Truck Simulator",
    "ats": "American Truck Simulator",
    "gta": "Grand Theft Auto", "grand theft auto": "Grand Theft Auto",
    "gta v": "Grand Theft Auto V", "gta 5": "Grand Theft Auto V",
    "roblox": "Roblox", "fifa": "FIFA", "ea fc": "EA FC",
    "call of duty": "Call of Duty", "cod": "Call of Duty",
    "warzone": "Call of Duty Warzone", "valorant": "Valorant",
    "league of legends": "League of Legends", "lol": "League of Legends",
    "rocket league": "Rocket League", "the sims": "The Sims",
    "sims": "The Sims", "zelda": "The Legend of Zelda",
    "mario kart": "Mario Kart", "super mario": "Super Mario",
    "pokemon": "Pokémon", "farming simulator": "Farming Simulator",
    "fs22": "Farming Simulator 22", "fs25": "Farming Simulator 25",
    "beamng": "BeamNG.drive", "assetto corsa": "Assetto Corsa",
    "gran turismo": "Gran Turismo", "forza horizon": "Forza Horizon",
    "apex legends": "Apex Legends", "overwatch": "Overwatch",
    "counter strike": "Counter-Strike", "cs2": "Counter-Strike 2",
    "dota": "Dota 2", "genshin": "Genshin Impact",
    "genshin impact": "Genshin Impact", "terraria": "Terraria",
    "stardew valley": "Stardew Valley", "fall guys": "Fall Guys",
    "brawl stars": "Brawl Stars", "clash royale": "Clash Royale",
    "clash of clans": "Clash of Clans", "candy crush": "Candy Crush",
    "tetris": "Tetris", "pac man": "Pac-Man", "pacman": "Pac-Man",
    "sonic": "Sonic", "kirby": "Kirby", "animal crossing":
        "Animal Crossing", "splatoon": "Splatoon",
    "red dead redemption": "Red Dead Redemption", "rdr2":
        "Red Dead Redemption 2", "cyberpunk": "Cyberpunk 2077",
    "elden ring": "Elden Ring", "dark souls": "Dark Souls",
    "the witcher": "The Witcher", "skyrim": "Skyrim",
    "fallout": "Fallout", "halo": "Halo", "doom": "Doom",
    "resident evil": "Resident Evil", "silent hill": "Silent Hill",
    "street fighter": "Street Fighter", "tekken": "Tekken",
    "mortal kombat": "Mortal Kombat", "super smash": "Super Smash Bros",
    "smash bros": "Super Smash Bros", "f1": "Formula 1",
    "formula 1": "Formula 1", "motogp": "MotoGP",
}

# Citta'/luoghi: alias normalizzato -> nome canonico (con alias EN/IT).
CITIES = {
    "lyon": "Lyon", "lione": "Lyon", "milano": "Milano", "milan": "Milano",
    "roma": "Roma", "rome": "Roma", "napoli": "Napoli", "naples": "Napoli",
    "torino": "Torino", "turin": "Torino", "firenze": "Firenze",
    "florence": "Firenze", "venezia": "Venezia", "venice": "Venezia",
    "bologna": "Bologna", "genova": "Genova", "genoa": "Genova",
    "palermo": "Palermo", "bari": "Bari", "catania": "Catania",
    "verona": "Verona", "padova": "Padova", "trieste": "Trieste",
    "parigi": "Parigi", "paris": "Parigi", "londra": "Londra",
    "london": "Londra", "berlino": "Berlino", "berlin": "Berlino",
    "monaco": "Monaco di Baviera", "munich": "Monaco di Baviera",
    "vienna": "Vienna", "wien": "Vienna", "praga": "Praga",
    "prague": "Praga", "varsavia": "Varsavia", "warsaw": "Varsavia",
    "madrid": "Madrid", "barcellona": "Barcellona",
    "barcelona": "Barcellona", "lisbona": "Lisbona", "lisbon": "Lisbona",
    "amsterdam": "Amsterdam", "bruxelles": "Bruxelles",
    "brussels": "Bruxelles", "copenaghen": "Copenaghen",
    "copenhagen": "Copenaghen", "stoccolma": "Stoccolma",
    "stockholm": "Stoccolma", "oslo": "Oslo", "helsinki": "Helsinki",
    "dublino": "Dublino", "dublin": "Dublino", "atene": "Atene",
    "athens": "Atene", "budapest": "Budapest", "bucarest": "Bucarest",
    "bucharest": "Bucarest", "sofia": "Sofia", "zagabria": "Zagabria",
    "zagreb": "Zagabria", "belgrado": "Belgrado", "belgrade": "Belgrado",
    "new york": "New York", "los angeles": "Los Angeles",
    "san francisco": "San Francisco", "chicago": "Chicago",
    "miami": "Miami", "toronto": "Toronto", "vancouver": "Vancouver",
    "tokyo": "Tokyo", "osaka": "Osaka", "seoul": "Seoul",
    "pechino": "Pechino", "beijing": "Pechino", "shanghai": "Shanghai",
    "hong kong": "Hong Kong", "singapore": "Singapore",
    "bangkok": "Bangkok", "dubai": "Dubai", "sydney": "Sydney",
    "melbourne": "Melbourne", "buenos aires": "Buenos Aires",
    "rio de janeiro": "Rio de Janeiro", "san paolo": "San Paolo",
    "sao paulo": "San Paolo", "citta del messico": "Città del Messico",
    "mexico city": "Città del Messico", "il cairo": "Il Cairo",
    "cairo": "Il Cairo", "istanbul": "Istanbul", "mosca": "Mosca",
    "moscow": "Mosca", "kiev": "Kiev", "kyiv": "Kiev",
    "zurigo": "Zurigo", "zurich": "Zurigo", "ginevra": "Ginevra",
    "geneva": "Ginevra", "marsiglia": "Marsiglia",
    "marseille": "Marsiglia", "nizza": "Nizza", "nice": "Nizza",
    "tolosa": "Tolosa", "toulouse": "Tolosa", "bordeaux": "Bordeaux",
    "nantes": "Nantes", "lilla": "Lilla", "lille": "Lilla",
    "amburgo": "Amburgo", "hamburg": "Amburgo", "colonia": "Colonia",
    "cologne": "Colonia", "francoforte": "Francoforte",
    "frankfurt": "Francoforte", "stoccarda": "Stoccarda",
    "stuttgart": "Stoccarda", "dusseldorf": "Düsseldorf",
}

# Tipo di contenuto: parola chiave -> intento canonico.
CONTENT_TYPES = {
    "tutorial": "tutorial", "guida": "tutorial", "howto": "tutorial",
    "gameplay": "gameplay", "walkthrough": "gameplay",
    "playthrough": "gameplay", "trailer": "trailer", "teaser": "trailer",
    "live": "live", "diretta": "live", "stream": "live",
    "streaming": "live", "shorts": "shorts", "short": "shorts",
    "compilation": "compilation", "raccolta": "compilation",
    "best of": "compilation", "recensione": "recensione",
    "review": "recensione", "unboxing": "unboxing",
    "vlog": "vlog", "documentario": "documentario",
    "documentary": "documentario", "intervista": "intervista",
    "interview": "intervista", "podcast": "podcast",
    "highlights": "highlights", "sintesi": "highlights",
    "reazione": "reazione", "reaction": "reazione",
    "challenge": "challenge", "sfida": "challenge",
    "speedrun": "speedrun", "mod": "mod", "mods": "mod",
    "addon": "mod", "dlc": "dlc", "aggiornamento": "aggiornamento",
    "update": "aggiornamento", "novita": "aggiornamento",
    "news": "aggiornamento", "full": "completo", "completo": "completo",
    "film completo": "completo", "episodio": "episodio",
    "episode": "episodio", "puntata": "episodio",
    "canzone": "musica", "song": "musica", "official video": "musica",
    "videoclip": "musica", "lyrics": "musica", "testo": "musica",
    "asmr": "asmr", "relax": "relax", "meditazione": "relax",
    "cartoon": "animazione", "cartoni": "animazione",
    "anime": "anime", "manga": "anime",
}

LANGUAGES = {
    "italiano": "it", "italiana": "it", "ita": "it", "it": "it",
    "inglese": "en", "english": "en", "eng": "en", "en": "en",
    "spagnolo": "es", "espanol": "es", "spanish": "es",
    "francese": "fr", "francais": "fr", "french": "fr",
    "tedesco": "de", "deutsch": "de", "german": "de",
    "portoghese": "pt", "portugues": "pt",
    "sottotitoli": "subs", "sub": "subs", "subs": "subs",
    "sub ita": "it-subs", "doppiato": "doppiato", "dub": "doppiato",
}

QUALITIES = {
    "8k": "4320p", "4320p": "4320p", "4k": "2160p", "2160p": "2160p",
    "uhd": "2160p", "2k": "1440p", "1440p": "1440p", "qhd": "1440p",
    "1080p": "1080p", "full hd": "1080p", "fullhd": "1080p",
    "fhd": "1080p", "720p": "720p", "hd": "720p", "480p": "480p",
    "hdr": "hdr", "60fps": "60fps", "60 fps": "60fps",
}

_CHANNEL_HINTS = {"canale", "channel", "ufficiale", "official",
                  "youtube", "youtuber", "streamer", "creator"}
# Parole mai stemmate (nomi propri, termini tecnici, prestiti).
_NO_STEM = {"video", "among", "us", "live", "shorts", "news", "bus",
            "plus", "series", "status", "analysis", "lyon", "paris",
            "minecraft", "fortnite", "roblox", "pokemon", "anime",
            "manga", "asmr", "hd", "4k", "8k", "ets2", "gta", "fifa"}


# ----------------------------------------------------------------------
# Normalizzazione, tokenizzazione, stemming
# ----------------------------------------------------------------------
def strip_accents(text: str) -> str:
    """Rimuove gli accenti: città -> citta, Pokémon -> Pokemon."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize_text(text: str) -> str:
    """Forma normalizzata: minuscole, senza accenti, separatori a spazio.

    "video-gattini" -> "video gattini"; "AmongUs" -> "among us";
    "Lyon!!  Among_Us" -> "lyon among us".
    """
    text = strip_accents(text or "")
    # camelCase / PascalCase: AmongUs -> Among Us, videoGattini -> video Gattini
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    text = text.lower()
    # trattini, underscore, slash, punti, punteggiatura = separatori;
    # apostrofi italiani (l'amico) idem.
    text = re.sub(r"[-_/\\|·•:;,.!?()\[\]{}<>\"'`´’+*&%$#@~^=]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Token normalizzati, stopword incluse."""
    return normalize_text(text).split()


def stem(token: str) -> str:
    """Stemming leggero IT/EN, conservativo.

    gattini/gattino/gatti/gatto -> gatt; cani/cane -> can;
    kittens -> kitten, cats -> cat, videos -> video.
    Parole in _NO_STEM e token corti restano invariati.
    """
    t = token.lower()
    if len(t) <= 3 or t in _NO_STEM or t.isdigit():
        return t
    # Italiano: diminutivi e desinenze comuni.
    for suffix in ("amente", "azioni", "azione", "amente", "issimi",
                   "issime", "issimo", "issima", "amente", "ando",
                   "endo", "are", "ere", "ire", "ato", "ata", "ati",
                   "ate", "ito", "ita", "iti", "ite", "ino", "ina",
                   "ini", "ine", "one", "oni", "etto", "etti", "etta",
                   "ette", "ello", "elli", "ella", "elle", "uccio",
                   "ucci", "uccia", "ucce"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            t = t[: -len(suffix)]
            break
    else:
        # Inglese: -ing/-ed/-es/-s (conservativo).
        if t.endswith("ies") and len(t) > 4:
            t = t[:-3] + "y"
        elif t.endswith("ing") and len(t) > 5:
            t = t[:-3]
            if len(t) >= 2 and t[-1] == t[-2]:
                t = t[:-1]
        elif t.endswith("ed") and len(t) > 4:
            t = t[:-2]
        elif t.endswith(("sses", "xes", "zes", "ches", "shes")):
            t = t[:-2]
        elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
            t = t[:-1]
    # Vocali finali italiane (gatto->gatt, cane->can, video protetto).
    if len(t) > 3 and t[-1] in "aeio" and t not in _NO_STEM:
        t = t[:-1]
    return t


def keywords_of(tokens: list[str]) -> list[str]:
    """Token senza stopword, deduplicati preservando l'ordine."""
    seen, out = set(), []
    for tok in tokens:
        if tok in STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


# ----------------------------------------------------------------------
# Correzione typo (edit distance contro vocabolario noto)
# ----------------------------------------------------------------------
def edit_distance(a: str, b: str, cap: int = 3) -> int:
    """Distanza di Levenshtein con tetto ``cap`` (early exit)."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        best = i
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
            best = min(best, cur[-1])
        if best > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def _vocabulary() -> set[str]:
    vocab = set(SYNONYMS) | set(CONTENT_TYPES) | set(LANGUAGES)
    for phrase in list(GAMES) + list(CITIES):
        vocab.update(phrase.split())
    vocab.update({"video", "episodio", "parte", "stagione", "canale",
                  "ufficiale", "gameplay", "tutorial", "trailer"})
    return vocab


_VOCAB = _vocabulary()


def correct_token(token: str) -> str | None:
    """Correzione probabile di un typo, o None se gia' noto/ignoto."""
    if token in _VOCAB or len(token) < 4 or token.isdigit():
        return None
    cap = 1 if len(token) < 6 else 2
    best, best_dist = None, cap + 1
    for word in _VOCAB:
        if abs(len(word) - len(token)) > cap:
            continue
        dist = edit_distance(token, word, cap)
        if dist < best_dist or (dist == best_dist and best
                                and len(word) < len(best)):
            best, best_dist = word, dist
    return best if best_dist <= cap else None


# ----------------------------------------------------------------------
# Analisi query
# ----------------------------------------------------------------------
@dataclass
class QueryVariant:
    text: str
    weight: float = 1.0
    kind: str = "originale"      # originale|normalizzata|tradotta|...
    pass_no: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QueryAnalysis:
    original: str
    normalized: str = ""
    tokens: list = field(default_factory=list)
    keywords: list = field(default_factory=list)
    stems: list = field(default_factory=list)
    entities: list = field(default_factory=list)   # {kind,value,alias}
    intents: dict = field(default_factory=dict)
    episode: int | None = None
    part: int | None = None
    season: int | None = None
    year: int | None = None
    quality: str = ""
    language: str = ""
    content_types: list = field(default_factory=list)
    corrections: dict = field(default_factory=dict)
    synonyms: dict = field(default_factory=dict)
    expanded_terms: list = field(default_factory=list)
    variants: list = field(default_factory=list)   # list[QueryVariant]

    def entity_values(self, kind: str | None = None) -> list[str]:
        return [e["value"] for e in self.entities
                if kind is None or e["kind"] == kind]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["variants"] = [v.to_dict() if isinstance(v, QueryVariant)
                            else v for v in self.variants]
        return data

    def summary(self) -> str:
        """Riepilogo leggibile per CLI/UI (--explain-query, chip)."""
        lines = [f"Query: {self.original!r} -> normalizzata: "
                 f"{self.normalized!r}",
                 f"Parole chiave: {', '.join(self.keywords) or '-'}"]
        if self.corrections:
            lines.append("Correzioni typo: " + ", ".join(
                f"{k}->{v}" for k, v in self.corrections.items()))
        if self.entities:
            lines.append("Entita': " + ", ".join(
                f"{e['kind']}={e['value']}" for e in self.entities))
        intents = []
        if self.episode is not None:
            intents.append(f"episodio {self.episode}")
        if self.part is not None:
            intents.append(f"parte {self.part}")
        if self.season is not None:
            intents.append(f"stagione {self.season}")
        if self.year:
            intents.append(f"anno {self.year}")
        if self.quality:
            intents.append(f"qualita' {self.quality}")
        if self.language:
            intents.append(f"lingua {self.language}")
        if self.content_types:
            intents.append("tipo " + "/".join(self.content_types))
        if self.intents.get("person_or_channel"):
            intents.append("persona/canale: "
                           + self.intents["person_or_channel"])
        if intents:
            lines.append("Intenti: " + ", ".join(intents))
        if self.synonyms:
            lines.append("Sinonimi/traduzioni: " + "; ".join(
                f"{k} -> {', '.join(v[:4])}"
                for k, v in self.synonyms.items()))
        if self.variants:
            lines.append("Varianti di ricerca:")
            for v in self.variants:
                lines.append(f"  [pass {v.pass_no} w={v.weight:.2f} "
                             f"{v.kind}] {v.text}")
        return "\n".join(lines)


def _find_phrases(normalized: str, table: dict, kind: str,
                  entities: list, consumed: set) -> None:
    """Trova frasi note (giochi/citta') dalla piu' lunga alla piu' corta."""
    for alias in sorted(table, key=len, reverse=True):
        if alias in consumed:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                     normalized):
            canonical = table[alias]
            if not any(e["kind"] == kind and e["value"] == canonical
                       for e in entities):
                entities.append({"kind": kind, "value": canonical,
                                 "alias": alias})
            consumed.update(alias.split())


def analyze_query(query: str, max_variants: int = 8) -> QueryAnalysis:
    """Analisi completa: token, entita', intenti, sinonimi, varianti."""
    original = (query or "").strip()
    normalized = normalize_text(original)
    tokens = normalized.split()
    analysis = QueryAnalysis(original=original, normalized=normalized,
                             tokens=tokens)

    # Correzioni typo sui token non noti (prima delle entita', cosi'
    # "amongs us" / "gattni" vengono recuperati).
    corrected = []
    for tok in tokens:
        fix = correct_token(tok)
        if fix:
            analysis.corrections[tok] = fix
            corrected.append(fix)
        else:
            corrected.append(tok)
    if analysis.corrections:
        normalized = " ".join(corrected)
        tokens = corrected
        analysis.normalized = normalized
        analysis.tokens = tokens

    analysis.keywords = keywords_of(tokens)
    analysis.stems = [stem(t) for t in analysis.keywords]

    # Entita': giochi e citta' (frasi lunghe prima).
    consumed: set = set()
    _find_phrases(normalized, GAMES, "gioco", analysis.entities, consumed)
    _find_phrases(normalized, CITIES, "citta", analysis.entities, consumed)

    # Intenti strutturati.
    m = re.search(r"\bs(\d{1,2})e(\d{1,3})\b", normalized)
    if m:
        analysis.season, analysis.episode = int(m.group(1)), int(m.group(2))
    else:
        m = re.search(r"\b(?:ep|episodio|episode|puntata)\.?\s*(\d{1,3})\b",
                      normalized)
        if m:
            analysis.episode = int(m.group(1))
        m = re.search(r"\b(?:stagione|season)\.?\s*(\d{1,2})\b", normalized)
        if m:
            analysis.season = int(m.group(1))
    m = re.search(r"\b(?:parte|part|pt)\.?\s*(\d{1,3})\b", normalized)
    if m:
        analysis.part = int(m.group(1))
    m = re.search(r"\b(19\d{2}|20\d{2})\b", normalized)
    if m:
        analysis.year = int(m.group(1))
    for alias in sorted(QUALITIES, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                     normalized):
            analysis.quality = QUALITIES[alias]
            break
    for alias in sorted(LANGUAGES, key=len, reverse=True):
        if alias in ("it", "en") and len(tokens) < 3:
            continue  # troppo ambiguo da solo
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                     normalized):
            analysis.language = LANGUAGES[alias]
            break
    for alias in sorted(CONTENT_TYPES, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                     normalized):
            kind = CONTENT_TYPES[alias]
            if kind not in analysis.content_types:
                analysis.content_types.append(kind)

    # Persona/canale candidata: parole con maiuscola iniziale
    # nell'originale, oppure hint espliciti (canale/official/...),
    # escludendo token gia' spiegati da giochi/citta'/tipi.
    explained = set(consumed)
    for alias, kind in CONTENT_TYPES.items():
        if kind in analysis.content_types:
            explained.update(alias.split())
    hints = [t for t in tokens if t in _CHANNEL_HINTS]
    capitalized = [w for w in re.findall(r"[A-Za-zÀ-ÿ][\wÀ-ÿ']*", original)
                   if w[:1].isupper() and normalize_text(w) not in explained
                   and normalize_text(w) not in STOPWORDS]
    remaining = [t for t in analysis.keywords
                 if t not in explained and t not in _CHANNEL_HINTS
                 and not t.isdigit()
                 and t not in CONTENT_TYPES and t not in LANGUAGES
                 and t not in QUALITIES]
    if hints and remaining:
        analysis.intents["person_or_channel"] = " ".join(remaining)
        analysis.entities.append({
            "kind": "canale", "value": " ".join(remaining).title(),
            "alias": " ".join(remaining)})
    elif len(capitalized) >= 2 and not analysis.entities:
        name = " ".join(capitalized)
        analysis.intents["person_or_channel"] = normalize_text(name)
        analysis.entities.append({"kind": "persona", "value": name,
                                  "alias": normalize_text(name)})

    # Sinonimi/traduzioni per parola chiave.
    for tok in analysis.keywords:
        syns = SYNONYMS.get(tok) or SYNONYMS.get(stem(tok)) or []
        # Anche via gruppo: se lo stem coincide con una voce del gruppo.
        if not syns:
            for group in SYNONYM_GROUPS:
                if any(stem(w) == stem(tok) for w in group):
                    syns = [w for w in group if w != tok]
                    break
        if syns:
            analysis.synonyms[tok] = syns[:6]
    expanded = list(analysis.keywords)
    for syns in analysis.synonyms.values():
        expanded.extend(syns[:3])
    for ent in analysis.entities:
        expanded.extend(normalize_text(ent["value"]).split())
    analysis.expanded_terms = keywords_of(expanded)

    analysis.variants = expand_query(analysis, max_variants=max_variants)
    return analysis


def expand_query(analysis: QueryAnalysis,
                 max_variants: int = 8) -> list[QueryVariant]:
    """Varianti ordinate e pesate per la ricerca approfondita."""
    variants: list[QueryVariant] = []
    seen: set[str] = set()

    def add(text: str, weight: float, kind: str, pass_no: int) -> None:
        text = re.sub(r"\s+", " ", (text or "").strip())
        key = normalize_text(text)
        if text and key not in seen and len(variants) < max_variants:
            seen.add(key)
            variants.append(QueryVariant(text, round(weight, 3), kind,
                                         pass_no))

    add(analysis.original, 1.0, "originale", 1)
    if analysis.corrections:
        add(analysis.normalized, 0.95, "corretta", 1)
    add(" ".join(analysis.keywords), 0.9, "parole chiave", 2)

    # Tradotta: sostituisci ogni keyword col primo sinonimo (spesso EN).
    translated = []
    for tok in analysis.keywords:
        syns = analysis.synonyms.get(tok) or []
        translated.append(syns[0] if syns else tok)
    if translated != analysis.keywords:
        add(" ".join(translated), 0.85, "tradotta/sinonimi", 2)

    # Entita' + intento: "Among Us Lyon", "Minecraft episodio 3".
    entity_names = [e["value"] for e in analysis.entities
                    if e["kind"] in ("gioco", "citta")]
    intent_bits = list(analysis.content_types)
    if analysis.episode is not None:
        intent_bits.append(f"ep {analysis.episode}")
    if analysis.part is not None:
        intent_bits.append(f"parte {analysis.part}")
    if analysis.year:
        intent_bits.append(str(analysis.year))
    if entity_names:
        add(" ".join(entity_names + intent_bits), 0.8,
            "entita+intento", 3)
        for name in entity_names:
            add(f'"{name}"', 0.65, "entita esatta", 3)
    person = analysis.intents.get("person_or_channel")
    if person:
        add(person, 0.75, "persona/canale", 3)
        add(f"{person} official", 0.6, "canale ufficiale", 3)

    # Sinonimi singoli forti (gattini -> kittens video).
    for tok, syns in analysis.synonyms.items():
        rest = [t for t in analysis.keywords if t != tok]
        add(" ".join([syns[0]] + rest), 0.7, f"sinonimo {tok}", 2)
    if analysis.keywords and len(analysis.keywords) > 1:
        add('"' + " ".join(analysis.keywords) + '"', 0.55,
            "frase esatta", 2)
    return variants


# ----------------------------------------------------------------------
# Piano di ricerca approfondita + fusione RRF
# ----------------------------------------------------------------------
@dataclass
class SearchPass:
    number: int
    name: str
    queries: list = field(default_factory=list)  # list[QueryVariant]
    weight: float = 1.0
    dynamic: bool = False        # pass 4: query dai risultati migliori

    def to_dict(self) -> dict:
        return {"number": self.number, "name": self.name,
                "weight": self.weight, "dynamic": self.dynamic,
                "queries": [q.to_dict() for q in self.queries]}


def build_search_plan(analysis: QueryAnalysis,
                      max_variants: int = 8) -> list[SearchPass]:
    """Piano multi-pass: originale -> varianti -> entita' -> correlati."""
    by_pass: dict[int, list[QueryVariant]] = {}
    for variant in analysis.variants[:max_variants]:
        by_pass.setdefault(variant.pass_no, []).append(variant)
    names = {1: "query originale", 2: "varianti espanse",
             3: "entita/canale", 4: "correlati dai migliori risultati"}
    weights = {1: 1.0, 2: 0.85, 3: 0.7, 4: 0.5}
    plan = [SearchPass(n, names[n], by_pass.get(n, []), weights[n])
            for n in (1, 2, 3) if by_pass.get(n)]
    plan.append(SearchPass(4, names[4], [], weights[4], dynamic=True))
    return plan


def related_queries(results, analysis: QueryAnalysis,
                    limit: int = 2) -> list[QueryVariant]:
    """Query correlate da titoli/canali dei migliori risultati (pass 4)."""
    known = set(analysis.expanded_terms) | set(analysis.keywords)
    counter: Counter = Counter()
    channels: Counter = Counter()
    for result in list(results)[:10]:
        title = getattr(result, "title", "") or (
            result.get("title", "") if isinstance(result, dict) else "")
        channel = getattr(result, "channel", "") or (
            result.get("channel", "") if isinstance(result, dict) else "")
        for tok in keywords_of(tokenize(title)):
            if tok not in known and len(tok) > 2 and not tok.isdigit():
                counter[tok] += 1
        if channel:
            channels[channel] += 1
    out: list[QueryVariant] = []
    base = " ".join(analysis.keywords[:3])
    for tok, _count in counter.most_common(limit):
        out.append(QueryVariant(f"{base} {tok}".strip(), 0.5,
                                "correlata", 4))
    if channels and len(out) < limit:
        top_channel = channels.most_common(1)[0][0]
        if normalize_text(top_channel) not in normalize_text(base):
            out.append(QueryVariant(f"{top_channel} {base}".strip(), 0.5,
                                    "canale correlato", 4))
    return out[:limit]


def _result_key(item) -> str:
    if isinstance(item, dict):
        return str(item.get("url") or item.get("id") or "")
    return str(getattr(item, "url", "") or getattr(item, "id", ""))


def reciprocal_rank_fusion(ranked_lists, k: int = 60) -> list:
    """Fonde liste ordinate con RRF pesata: sum(w / (k + rank)).

    ``ranked_lists``: iterable di (lista_risultati, peso). Restituisce
    i risultati unici ordinati per punteggio RRF decrescente; sugli
    oggetti imposta ``rrf_score`` e ``found_in_passes`` se presenti
    come attributi/dataclass, sui dict le chiavi omonime.
    """
    scores: dict[str, float] = {}
    items: dict[str, object] = {}
    passes: dict[str, list] = {}
    for pass_index, entry in enumerate(ranked_lists, 1):
        if isinstance(entry, tuple) and len(entry) == 2:
            results, weight = entry
        else:
            results, weight = entry, 1.0
        for rank, item in enumerate(results or [], 1):
            key = _result_key(item)
            if not key:
                continue
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            items.setdefault(key, item)
            passes.setdefault(key, [])
            if pass_index not in passes[key]:
                passes[key].append(pass_index)
    ordered = sorted(items.values(),
                     key=lambda it: scores[_result_key(it)], reverse=True)
    for item in ordered:
        key = _result_key(item)
        if isinstance(item, dict):
            item["rrf_score"] = round(scores[key], 6)
            item["found_in_passes"] = passes[key]
        else:
            try:
                item.rrf_score = round(scores[key], 6)
                item.found_in_passes = passes[key]
            except Exception:
                pass
    return ordered


def match_metadata(analysis: QueryAnalysis, title: str,
                   channel: str = "", description: str = "") -> dict:
    """Corrispondenze keyword/entita'/intento di un risultato.

    Restituisce matched_keywords, matched_entities, intent_match e un
    bonus in [0, 0.12] da sommare allo score senza perdere precisione:
    premia chi contiene davvero entita' e keyword espanse (sinonimi
    inclusi), episodio/anno/tipo giusti.
    """
    haystack = normalize_text(f"{title} {channel} {description}")
    hay_tokens = set(haystack.split())
    hay_stems = {stem(t) for t in hay_tokens}
    matched = []
    for term in analysis.expanded_terms:
        if term in hay_tokens or stem(term) in hay_stems:
            matched.append(term)
    matched_entities = []
    for ent in analysis.entities:
        alias = ent.get("alias", "")
        value = normalize_text(ent["value"])
        if alias and alias in haystack or value in haystack:
            matched_entities.append(ent["value"])
    intent_hits, intent_total = 0, 0
    if analysis.episode is not None:
        intent_total += 1
        if re.search(rf"\b(?:ep|episodio|episode|puntata)\.?\s*"
                     rf"{analysis.episode}\b", haystack) or \
                re.search(rf"\bs\d{{1,2}}e{analysis.episode:02d}\b",
                          haystack):
            intent_hits += 1
    if analysis.part is not None:
        intent_total += 1
        if re.search(rf"\b(?:parte|part|pt)\.?\s*{analysis.part}\b",
                     haystack):
            intent_hits += 1
    if analysis.year:
        intent_total += 1
        intent_hits += str(analysis.year) in hay_tokens
    for kind in analysis.content_types:
        intent_total += 1
        aliases = [a for a, k in CONTENT_TYPES.items() if k == kind]
        intent_hits += any(a in haystack for a in aliases)
    intent_match = intent_hits / intent_total if intent_total else 0.0
    keyword_ratio = (len(matched) / len(analysis.expanded_terms)
                     if analysis.expanded_terms else 0.0)
    entity_ratio = (len(matched_entities) / len(analysis.entities)
                    if analysis.entities else 0.0)
    bonus = round(min(0.12, 0.05 * keyword_ratio + 0.05 * entity_ratio
                      + 0.02 * intent_match), 4)
    return {"matched_keywords": matched,
            "matched_entities": matched_entities,
            "intent_match": round(intent_match, 3),
            "keyword_bonus": bonus}

def keyword_boost_plan(query, max_variants=16):
    """Varianti spinte: frase esatta, intitle, autore, anno, operatori."""
    a=analyze_query(query,max_variants=max_variants); out=[]; seen=set()
    def add(q,w,why):
        q=" ".join(str(q).split())
        if q and q.lower() not in seen: seen.add(q.lower()); out.append({"query":q,"weight":w,"reason":why})
    add(query,1.0,"originale"); add(f'"{query}"',.95,"frase esatta")
    add(f"intitle:{query}",.9,"titolo")
    for v in a.variants: add(v.text if hasattr(v,"text") else str(v),.8,"variante analisi")
    kws=keywords_of(tokenize(normalize_text(query)))
    if kws: add(" ".join(kws),.85,"solo keyword"); add(" ".join(kws[:3]),.7,"keyword core")
    return out[:max_variants]
