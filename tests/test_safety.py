from core.safety import contains_blocked_keyword, point_in_region, window_meets_min_size
from core.types import Point, Region, WindowInfo


def test_contains_blocked_keyword():
    assert contains_blocked_keyword("请发一下验证码", ["验证码"]) == "验证码"
    assert contains_blocked_keyword("你好", ["验证码"]) is None


def test_window_meets_min_size():
    window = WindowInfo(1, "WeChat", "", Region(0, 0, 900, 700))

    assert window_meets_min_size(window, 900, 700)
    assert not window_meets_min_size(window, 901, 700)


def test_point_in_region():
    assert point_in_region(Point(5, 5), Region(0, 0, 10, 10))
    assert not point_in_region(Point(11, 5), Region(0, 0, 10, 10))

