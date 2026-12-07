import unittest

import numpy as np

import educelab.imgproc.properties as props


class TestDynamicRange(unittest.TestCase):
    def test_u8_dtype(self):
        self.assertEqual(props.dynamic_range(np.uint8), (0, 255))

    def test_u16_dtype(self):
        self.assertEqual(props.dynamic_range(np.uint16), (0, 65535))

    def test_f32_dtype(self):
        self.assertEqual(props.dynamic_range(np.float32), (0.0, 1.0))

    def test_f64_dtype(self):
        self.assertEqual(props.dynamic_range(np.float64), (0.0, 1.0))

    def test_u8_image(self):
        x = np.zeros((5, 5), dtype=np.uint8)
        self.assertEqual(props.dynamic_range(x), (0, 255))

    def test_u16_image(self):
        x = np.zeros((5, 5), dtype=np.uint16)
        self.assertEqual(props.dynamic_range(x), (0, 65535))

    def test_f32_image(self):
        x = np.zeros((5, 5), dtype=np.float32)
        self.assertEqual(props.dynamic_range(x), (0.0, 1.0))

    def test_f64_image(self):
        x = np.zeros((5, 5), dtype=np.float64)
        self.assertEqual(props.dynamic_range(x), (0.0, 1.0))

    def test_unsupported_types(self):
        self.assertRaises(ValueError, props.dynamic_range, int)
        self.assertRaises(ValueError, props.dynamic_range, float)
        self.assertRaises(ValueError, props.dynamic_range, np.uint32)
        self.assertRaises(ValueError, props.dynamic_range, np.uint64)
        self.assertRaises(ValueError, props.dynamic_range, np.int8)
        self.assertRaises(ValueError, props.dynamic_range, np.int16)
        self.assertRaises(ValueError, props.dynamic_range, np.int32)
        self.assertRaises(ValueError, props.dynamic_range, np.int64)


if __name__ == "__main__":
    unittest.main()
