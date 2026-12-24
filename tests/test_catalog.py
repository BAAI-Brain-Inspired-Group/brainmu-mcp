"""Offline checks for the public BrainRosetta search protocol."""
import io
import json
import unittest
from unittest.mock import patch

from brainmu_mcp.brainrosetta.catalog import search_brainrosetta_datasets as search


def page(total, *rows):
    return io.BytesIO(json.dumps({"ok": True, "code": 0, "data": {"total": total, "list": rows}}).encode())


class CatalogTests(unittest.TestCase):
    def setUp(self):
        network = patch("brainmu_mcp.brainrosetta.catalog.urlopen")
        self.request = network.start()
        self.addCleanup(network.stop)
        self.ccep = dict(datasetName="CCEP ECoG Dataset Across Age 4-51", uriName="CCEP_ECoG_Dataset_Across_Age_4_51",
                         datasetId="1468828718643136", datasetType=1, profiles="patients", totalSize="175.06 MB")
        self.nsd = dict(datasetName="The Natural Scenes Dataset (NSD)", uriName="Natural_Scenes",
                        datasetId="3862626024289434", tags=["Human", "Request Access"])

    def test_filter_and_rank_before_pagination(self):
        def pages():
            return [
                page(4, dict(self.nsd, datasetName="Mouse", datasetId="1", profiles="AllenSDK"),
                     dict(self.nsd, datasetName="NSD2", datasetId="2")),
                page(4, self.nsd, dict(self.nsd, uriName="NSD", datasetId="0009007199254740993")),
            ]

        self.request.side_effect = pages() + pages()
        first = search(" nsd ", limit=2)
        self.assertEqual((first["total"], first["next_offset"]), (3, 2))
        self.assertEqual([d["dataset_id"] for d in first["datasets"]], ["0009007199254740993", self.nsd["datasetId"]])
        self.assertEqual(first["datasets"][1]["access"], "Request Access")
        self.assertNotIn("download_setup", first)
        self.assertEqual(first["catalog_total"], 4)
        self.assertEqual(first["datasets"][0]["match"], "name_or_uri")
        last = search("nsd", offset=2, limit=2)
        self.assertEqual([d["dataset_id"] for d in last["datasets"]], ["2"])
        self.assertIsNone(last["next_offset"])
        for call, offset in zip(self.request.call_args_list, [0, 2, 0, 2], strict=True):
            request = call.args[0]
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(request.full_url,
                             "https://brainrosetta.baai.ac.cn/api/dataset/public/search/v2/getAllDataset")
            self.assertEqual(request.header_items(), [("Content-type", "application/json")])
            self.assertEqual(json.loads(request.data), dict(datasetName="nsd", offset=offset, limit=200))

    def test_browse_one_page_and_build_commands(self):
        self.request.return_value = page(9, self.ccep, dict(self.nsd, datasetType=3, tags=["Open Access"]),
                                         dict(self.nsd, datasetId="2", tags=None, uriName="a/b ?"))
        result = search("  ", offset=3, limit=3)
        self.assertEqual(json.loads(self.request.call_args.args[0].data), dict(offset=3, limit=3))
        self.assertEqual((result["total"], result["next_offset"]), (9, 6))
        opened, restricted, unknown = result["datasets"]
        self.assertEqual([opened["access"], restricted["access"], unknown["access"]],
                         ["Open Access", "Request Access", "Unknown"])
        self.assertEqual(unknown["detail_url"], "https://brainrosetta.baai.ac.cn/dataset/a%2Fb%20%3F")
        self.assertEqual(opened["download_command"],
                         "brainrosetta download --dataset 1468828718643136 --save-path ~/Downloads/brainrosetta")
        self.assertNotIn("175.06 MB", json.dumps(result))

    def test_profiles_require_a_whole_word_match_and_follow_names(self):
        rows = [dict(self.nsd, profiles="accepted"), self.ccep,
                dict(self.nsd, datasetId="3", profiles="Repeated CCEP recordings.")]
        self.request.side_effect = [page(3, *rows), page(3, *rows), page(1, rows[0])]
        first = search("CCEP", limit=1)
        self.assertEqual((first["total"], first["catalog_total"], first["next_offset"]), (2, 3, 1))
        self.assertEqual(first["datasets"][0]["dataset_id"], self.ccep["datasetId"])
        second = search("CCEP", offset=1)
        self.assertEqual(second["datasets"][0]["match"], "profile")
        self.assertEqual(second["datasets"][0]["dataset_id"], "3")
        self.assertIsNone(second["next_offset"])
        result = search("CCEP")
        self.assertEqual((result["total"], result["datasets"], result["next_offset"]), (0, [], None))
        self.assertEqual(result["catalog_total"], 1)
        self.assertNotIn("download_setup", result)

    def test_profile_phrase_retries_literal_spaces(self):
        self.request.side_effect = [page(0), page(1, dict(self.nsd, profiles="Motor imagery EEG."))]
        result = search("motor imagery EEG")
        self.assertEqual(result["datasets"][0]["match"], "profile")
        self.assertEqual(json.loads(self.request.call_args.args[0].data)["datasetName"], "motor imagery EEG")

    def test_invalid_arguments_never_contact_service(self):
        for kwargs in [dict(offset=-1), dict(limit=0), dict(limit=201), dict(limit=True), dict(query=None)]:
            with self.subTest(kwargs), self.assertRaises(ValueError):
                search(**kwargs)
        self.request.assert_not_called()

    def test_malformed_pages_and_unsafe_ids(self):
        for reply in [io.BytesIO(b"<html>"), io.BytesIO(b'{"ok":false,"code":1}'), page(1), page(-1),
                      page(1, None), page(1, dict(self.ccep, datasetId="123 --save-path /")),
                      page(1, dict(self.ccep, datasetId=None)), page(1, dict(self.ccep, datasetId="１２３"))]:
            self.request.return_value = reply
            with self.assertRaisesRegex(ValueError, "BrainRosetta"):
                search()
        self.request.side_effect = [page(2, self.ccep), page(2, self.ccep)]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            search("CCEP")
        self.request.side_effect = TimeoutError()
        with self.assertRaisesRegex(ValueError, "request failed"):
            search()

    def test_exact_uri_uses_public_detail_status_only(self):
        def detail(**options):
            return io.BytesIO(json.dumps(dict(ok=True, code=0, data=dict(self.ccep, **options))).encode())

        uri = self.ccep["uriName"]
        self.request.side_effect = [detail(dataReady=1, totalSizeByte=43, objPrefixKs3="hidden"),
                                    detail(dataReady=0), detail(), detail(uriName="other")]
        result = search(uri_name=uri)
        self.assertNotIn("hidden", json.dumps(result))
        self.assertIn("approval", result["download_setup"]["instructions"])
        self.assertNotIn("login", result["download_setup"])
        item = result["datasets"][0]
        self.assertTrue(item["data_ready"])
        self.assertEqual(item["reported_bytes"], 43)
        self.assertTrue(item["preview_url"].endswith(uri + "?tab=preview"))
        self.assertTrue(self.request.call_args.args[0].full_url.endswith("getDetail?uriName=" + uri))
        pending = search(uri_name=uri)["datasets"][0]
        self.assertFalse(pending["data_ready"])
        self.assertNotIn("download_command", pending)
        self.assertIsNone(search(uri_name=uri)["datasets"][0]["data_ready"])
        with self.assertRaisesRegex(ValueError, "matching"):
            search(uri_name=uri)
        with self.assertRaisesRegex(ValueError, "alone"):
            search(query="CCEP", uri_name=uri)

    def test_search_handles_spaces_in_hyphenated_titles(self):
        self.request.return_value = page(1, dict(self.ccep, datasetName="Music-EEG", uriName="Music_EEG"))
        self.assertEqual(search("Music EEG")["total"], 1)
        self.assertEqual(json.loads(self.request.call_args.args[0].data)["datasetName"], "Music_EEG")
