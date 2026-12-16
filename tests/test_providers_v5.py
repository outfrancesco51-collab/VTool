"""Test provider v5: PeerTube/Sepia, NASA, Library of Congress.

Solo fixture offline: nessuna rete, il fetcher e' sempre iniettato.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtool.core import VideoResult
from vtool.providers import (
    DEFAULT_SITES, PROVIDER_INFO, parse_loc, parse_nasa, parse_peertube,
    search_all,
)

PEERTUBE_FIXTURE = {"total": 3, "data": [
    {  # forma Sepia Search: thumbnailUrl/embedUrl assoluti
        "uuid": "11111111-2222-3333-4444-555555555555",
        "name": "Linux ep 3 - tutorial",
        "description": "<p>Guida <b>completa</b></p>",
        "duration": 754, "views": 12345, "nsfw": False,
        "url": "https://video.example.org/w/abc123",
        "thumbnailUrl": "https://video.example.org/thumbs/abc.jpg",
        "embedUrl": "https://video.example.org/videos/embed/abc123",
        "publishedAt": "2024-03-05T10:20:30.000Z",
        "channel": {"name": "linuxchan", "displayName": "Linux Chan",
                    "url": "https://video.example.org/c/linuxchan"},
        "account": {"name": "mario", "displayName": "Mario"},
    },
    {  # forma istanza PeerTube: path relativi all'istanza d'origine
        "shortUUID": "xyz789", "name": "Secondo video", "duration": 60,
        "views": 7, "url": "https://tube.altro.example/w/xyz789",
        "thumbnailPath": "/lazy-static/thumbnails/xyz.jpg",
        "embedPath": "/videos/embed/xyz789",
        "createdAt": "2023-01-02T00:00:00.000Z",
        "channel": {"name": "altro"},
    },
    {"uuid": "nsfw1", "name": "Da scartare", "nsfw": True,
     "url": "https://video.example.org/w/nsfw1"},
    {"uuid": "nourl", "name": "Senza URL"},
    "non-un-dict",
]}

NASA_FIXTURE = {"collection": {"items": [
    {"href": "https://images-assets.nasa.gov/video/ISS-1/collection.json",
     "data": [{"nasa_id": "ISS-1", "title": "ISS ep 3 tour",
               "description": "Tour <i>della</i> stazione",
               "date_created": "2022-11-30T00:00:00Z",
               "center": "JSC", "media_type": "video"}],
     "links": [{"href": "https://images-assets.nasa.gov/video/ISS-1/"
                          "ISS-1~thumb.jpg",
                "rel": "preview", "render": "image"}]},
    {"data": [{"nasa_id": "IMG-1", "title": "Foto", "media_type": "image"}],
     "links": [{"href": "https://images-assets.nasa.gov/image/IMG-1.jpg",
                "rel": "preview", "render": "image"}]},
    {"data": [{"title": "Senza nasa_id", "media_type": "video"}]},
    {"data": []},
    "non-un-dict",
]}}

LOC_FIXTURE = {"results": [
    {"id": "https://www.loc.gov/item/2021600001/",
     "title": "Film ep 3 del 1942",
     "date": "1942",
     "description": ["Prima parte.", "Seconda parte."],
     "contributor": ["Regista, Mario"],
     "image_url": "//cdn.loc.gov/thumb.jpg",
     "resources": [{"files": [
         {"url": "https://tile.loc.gov/film.mp4"}]}]},
    {"url": "https://www.loc.gov/item/2021600002/",
     "title": "Altro film", "date": "1939-09-01",
     "description": "Descrizione singola",
     "item": {"contributor": "Studio X", "summary": "Riassunto"},
     "image_url": "https://cdn.loc.gov/altra.jpg"},
    {"title": "Senza URL ne id"},
    "non-un-dict",
]}


class TestParsePeertube(unittest.TestCase):
    def test_sepia_shape(self):
        out = parse_peertube(PEERTUBE_FIXTURE)
        self.assertEqual(len(out), 2)  # nsfw + senza URL + non-dict fuori
        first = out[0]
        self.assertEqual(first["platform"], "peertube")
        self.assertEqual(first["title"], "Linux ep 3 - tutorial")
        self.assertEqual(first["channel"], "Linux Chan")
        self.assertEqual(first["channel_url"],
                         "https://video.example.org/c/linuxchan")
        self.assertEqual(first["duration"], 754)
        self.assertEqual(first["views"], 12345)
        self.assertEqual(first["upload_date"], "20240305")
        self.assertEqual(first["description"], "Guida completa")
        self.assertEqual(first["embed_url"],
                         "https://video.example.org/videos/embed/abc123")
        VideoResult(**first)  # compatibilita' campi

    def test_instance_relative_paths_resolved_on_origin_host(self):
        second = parse_peertube(PEERTUBE_FIXTURE)[1]
        self.assertEqual(
            second["thumbnail"],
            "https://tube.altro.example/lazy-static/thumbnails/xyz.jpg")
        self.assertEqual(second["embed_url"],
                         "https://tube.altro.example/videos/embed/xyz789")
        self.assertEqual(second["upload_date"], "20230102")
        VideoResult(**second)

    def test_malformed_payloads(self):
        for payload in (None, {}, {"data": None}, {"data": [None, 42]}):
            self.assertEqual(parse_peertube(payload), [])


class TestParseNasa(unittest.TestCase):
    def test_video_only_and_details_url(self):
        out = parse_nasa(NASA_FIXTURE)
        self.assertEqual(len(out), 1)  # image + senza id + vuoti fuori
        item = out[0]
        self.assertEqual(item["platform"], "nasa")
        self.assertEqual(item["id"], "ISS-1")
        self.assertEqual(item["url"],
                         "https://images.nasa.gov/details/ISS-1")
        self.assertEqual(item["channel"], "JSC")
        self.assertEqual(item["upload_date"], "20221130")
        self.assertTrue(item["thumbnail"].endswith("~thumb.jpg"))
        self.assertEqual(item["preview_url"], "")  # href = collection.json
        VideoResult(**item)

    def test_malformed_payloads(self):
        for payload in (None, {}, {"collection": None},
                        {"collection": {"items": [None, {"data": "x"}]}}):
            self.assertEqual(parse_nasa(payload), [])


class TestParseLoc(unittest.TestCase):
    def test_results_shape(self):
        out = parse_loc(LOC_FIXTURE)
        self.assertEqual(len(out), 2)
        first, second = out
        self.assertEqual(first["platform"], "loc")
        self.assertEqual(first["url"],
                         "https://www.loc.gov/item/2021600001/")
        self.assertEqual(first["channel"], "Regista, Mario")
        self.assertEqual(first["description"],
                         "Prima parte. Seconda parte.")
        self.assertEqual(first["thumbnail"], "https://cdn.loc.gov/thumb.jpg")
        self.assertEqual(first["preview_url"],
                         "https://tile.loc.gov/film.mp4")
        self.assertEqual(first["upload_date"], "19420101")  # anno -> 1 gen
        self.assertEqual(second["channel"], "Studio X")
        self.assertEqual(second["upload_date"], "19390901")
        VideoResult(**first)
        VideoResult(**second)

    def test_malformed_payloads(self):
        for payload in (None, {}, {"results": None},
                        {"results": [None, {"date": "boh"}]}):
            self.assertEqual(parse_loc(payload), [])


class TestSearchAllV5(unittest.TestCase):
    def test_new_providers_integrated_and_urls(self):
        seen_urls = []

        def fetcher(url):
            seen_urls.append(url)
            if "sepiasearch.org" in url:
                return PEERTUBE_FIXTURE
            if "images-api.nasa.gov" in url:
                return NASA_FIXTURE
            if "loc.gov" in url:
                return LOC_FIXTURE
            raise AssertionError(f"URL inatteso: {url}")

        results, errors = search_all(
            "ep 3", sites=["peertube", "nasa", "loc"],
            limit=5, fetcher=fetcher)
        self.assertEqual(errors, {})
        self.assertEqual({r["platform"] for r in results},
                         {"peertube", "nasa", "loc"})
        self.assertEqual(len(results), 5)  # 2 + 1 + 2, nessun duplicato
        joined = "\n".join(seen_urls)
        self.assertIn("sepiasearch.org/api/v1/search/videos", joined)
        self.assertIn("search=ep+3", joined)
        self.assertIn("nsfw=false", joined)
        self.assertIn("media_type=video", joined)
        self.assertIn("page_size=5", joined)
        self.assertIn("loc.gov/film-and-videos/", joined)
        self.assertIn("fo=json", joined)
        self.assertIn("c=25", joined)  # primo c ammesso >= limit

    def test_error_isolation(self):
        def fetcher(url):
            if "nasa" in url:
                raise RuntimeError("nasa down")
            if "sepiasearch" in url:
                return PEERTUBE_FIXTURE
            return LOC_FIXTURE

        results, errors = search_all(
            "ep 3", sites=["peertube", "nasa", "loc"], fetcher=fetcher)
        self.assertIn("nasa", errors)
        self.assertIn("nasa down", errors["nasa"])
        self.assertEqual({r["platform"] for r in results},
                         {"peertube", "loc"})

    def test_aliases_deduped(self):
        calls = []

        def fetcher(url):
            calls.append(url)
            return PEERTUBE_FIXTURE

        results, errors = search_all(
            "ep 3", sites=["sepia", "peertube", "PeerTube"],
            fetcher=fetcher)
        self.assertEqual(errors, {})
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 2)

    def test_defaults_and_exclusions(self):
        for site in ("peertube", "nasa", "loc"):
            self.assertIn(site, DEFAULT_SITES)
            self.assertTrue(PROVIDER_INFO[site]["search"])
            self.assertFalse(PROVIDER_INFO[site]["url_only"])
        # Openverse: solo immagini/audio. Europeana: richiede chiave.
        self.assertNotIn("openverse", PROVIDER_INFO)
        self.assertNotIn("europeana", PROVIDER_INFO)
        # TED: nessuna API di ricerca pubblica -> URL-only.
        self.assertTrue(PROVIDER_INFO["ted"]["url_only"])
        results, errors = search_all(
            "talk", sites=["ted"], fetcher=lambda url: {})
        self.assertEqual(results, [])
        self.assertIn("URL-only", errors["ted"])


if __name__ == "__main__":
    unittest.main()
