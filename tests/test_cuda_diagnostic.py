import unittest
from tools.cuda_diagnostic import driver_libraries


class LibraryMaps(unittest.TestCase):
    def test_only_driver(self):
        lines = [
            "a-b r-xp 123 08:01 42 /usr/local/cuda/compat/libcuda.so.570.123.1",
            "c-d r--p 123 08:01 42 /usr/local/cuda/compat/libcuda.so.570.123.1",
            "e-f r-xp 123 08:01 43 /usr/lib/libcudart.so.12",
            "a-b r-xp 123 08:01 42 /usr/lib/libcuda.so.1 (deleted)",
            "a-b rw-p 000 00:00 0",
        ]
        self.assertEqual(
            driver_libraries("\n".join(lines)),
            [
                "/usr/lib/libcuda.so.1 (deleted)",
                "/usr/local/cuda/compat/libcuda.so.570.123.1",
            ],
        )
