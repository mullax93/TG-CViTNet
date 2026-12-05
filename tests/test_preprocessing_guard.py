"""Checks requiring only the pinned preprocessing packages, no MRI download."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import prepare_figshare_cache as prep
import ensure_figshare_data as staging


class PreprocessingGuardTests(unittest.TestCase):
    def test_disabled_backend_is_restored_and_matches_probe(self):
        prep.cv2.setUseOptimized(False)
        prep.cv2.ipp.setUseIPP(False)
        with contextlib.redirect_stdout(io.StringIO()):report=prep.configure_preprocessing()
        self.assertFalse(report['initial_optimized'])
        self.assertFalse(report['initial_ipp'])
        self.assertTrue(report['ipp'])
        self.assertEqual(report['resize_probe_sha256'],prep.RESIZE_PROBE_SHA256)

    def test_already_initialized_avx512_is_rejected(self):
        with patch.object(prep.cv2.ipp,'getIppVersion',return_value='ippIP AVX-512F/CD/BW/DQ/VL (k0)'),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'IPP AVX2 dispatch path'):prep.configure_preprocessing()

    def test_wrong_version_rejected(self):
        with patch.object(prep.cv2,'__version__','4.12.0'),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'package versions differ'):prep.configure_preprocessing()

    def test_wrong_resize_result_rejected(self):
        with patch.object(prep.cv2,'resize',return_value=prep.np.zeros((224,224),prep.np.uint8)),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'resize backend differs'):prep.configure_preprocessing()

    def test_bad_environment_stops_before_download(self):
        import json
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);split=root/'split.json'
            split.write_text(json.dumps({'data_sha256':{'images.npy':'0'*64}}))
            with patch.object(staging,'configure_preprocessing',side_effect=RuntimeError('bad environment')),patch.object(staging,'download') as download:
                with self.assertRaisesRegex(RuntimeError,'bad environment'):
                    staging.ensure(root/'drive',root/'local',root/'raw_drive',root/'raw_local',split)
                download.assert_not_called()


if __name__=='__main__':unittest.main()
