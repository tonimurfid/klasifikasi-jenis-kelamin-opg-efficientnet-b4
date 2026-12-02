"""Synthetic display checks only; no trained weights or dataset required."""
import unittest

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from render_case_assets import full_square_display, map_diagnostics


class PaddingDisplayTests(unittest.TestCase):
    def test_padding_peak_preserved_without_crop_or_renormalization(self):
        image=Image.new('L',(9,3),100)
        maps=torch.zeros(1,9,9)
        maps[0,0,4]=1
        maps[0,4,4]=.1
        pixels,cam,rect=full_square_display(image,maps,0)
        self.assertEqual(tuple(pixels.shape),(3,9,9))
        self.assertEqual(rect,(0,3,9,3))
        torch.testing.assert_close(cam,maps[0])
        self.assertEqual(float(pixels[:,0,:].sum()),0)
        torch.testing.assert_close(pixels[:,3:6,:],TF.to_tensor(image.convert('RGB')))
        stats=map_diagnostics(cam,rect)
        self.assertTrue(stats['peak_in_padding'])
        self.assertAlmostEqual(stats['radiograph_region_max'],.1)
        self.assertEqual(stats['display_map_max'],1)

    def test_odd_padding_and_nonzero_fill_match_transform_geometry(self):
        pixels,cam,rect=full_square_display(Image.new('L',(4,7),80),torch.ones(1,5,5)*.2,17)
        self.assertEqual(rect,(1,0,4,7))
        self.assertEqual(tuple(pixels.shape),(3,7,7))
        self.assertAlmostEqual(float(pixels[0,0,0]),17/255)
        self.assertAlmostEqual(float(cam.max()),.2)

    def test_square_image_has_no_padding(self):
        _,cam,rect=full_square_display(Image.new('L',(4,4)),torch.ones(1,4,4),0)
        stats=map_diagnostics(cam,rect)
        self.assertFalse(stats['peak_in_padding'])
        self.assertIsNone(stats['padding_region_max'])
        self.assertEqual(stats['padding_normalized_map_sum_fraction'],0)

    def test_zero_map_is_not_artificially_amplified(self):
        _,cam,rect=full_square_display(Image.new('L',(9,3)),torch.zeros(1,4,4),0)
        stats=map_diagnostics(cam,rect)
        self.assertTrue(stats['all_zero'])
        self.assertIsNone(stats['padding_normalized_map_sum_fraction'])


if __name__=='__main__':
    unittest.main()
