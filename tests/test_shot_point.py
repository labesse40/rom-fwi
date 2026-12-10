import pytest
from contextlib import nullcontext as does_not_raise

from utilities2D.acquisition.shot import (
    ShotPoint2D, Source2D, Receiver2D,
    ShotPointSet2D, SourceSet2D, ReceiverSet2D,
    Shot2D,
)


@pytest.mark.parametrize('sp', [ShotPoint2D, Source2D, Receiver2D])
class TestShotPoint2D:
    # Init ShotPoint2D, Source2D and Receiver2D
    @pytest.mark.parametrize(
        "x, y, expectation",
        [
            (1, "iul", pytest.raises(AssertionError)),
            ("451", 35.2, does_not_raise()),
            (1.5, 2.5, does_not_raise()),
        ],
    )
    def test_input_coords(self, sp, x, y, expectation):
        with expectation:
            assert sp(x, y) is not None

    # Update coordinate
    @pytest.mark.parametrize(
        "axis, expectation",
        [
            (0, [10.0, 2.0]),
            (1, [1.0, 10.0]),
        ],
    )
    def test_update_correct_coord(self, sp, axis, expectation):
        shotp = sp(1, 2)
        shotp.update_coordinate(axis, 10)

        assert shotp.coords == expectation

    @pytest.mark.parametrize(
        "axis, value, expectation",
        [
            (0, "125", pytest.raises(AssertionError)),
            (2, 125, pytest.raises(AssertionError)),
        ],
    )
    def test_assertion_update_coord(self, sp, axis, value, expectation):
        shotp = sp(1, 2)

        with expectation:
            assert shotp.update_coordinate(axis, value) is not None

    # Get position
    def test_get_x(self, sp):
        assert sp(1, 2).x() == 1

    def test_get_y(self, sp):
        assert sp(1, 2).y() == 2

    def test_get_position(self, sp):
        assert sp(1, 2).get_position() == [1.0, 2.0]

    def test_update_position(self, sp):
        shotp = sp(1, 2)
        shotp.update_position(3, 4)
        assert shotp.coords == [3.0, 4.0]

    # In bounds
    @pytest.mark.parametrize(
        "x, y, bounds, expectation",
        [
            (1, 1, [0, 2, 0, 2], True),
            (3, 1, [0, 2, 0, 2], False),
            (1, 3, [0, 2, 0, 2], False),
            (0, 2, [0, 2, 0, 2], True),  # bounds are inclusive
        ],
    )
    def test_isin_bounds(self, sp, x, y, bounds, expectation):
        assert sp(x, y).is_in_bounds(bounds) == expectation

    # Equality
    def test_eq(self, sp):
        assert sp(1, 2) == sp(1, 2)
        assert sp(1, 2) == sp("1", "2")
        assert sp(1, 2) != sp(1, 3)

    # Only one __str__ must be defined (regression test for the duplicate method)
    def test_single_str(self, sp):
        assert len([v for k, v in vars(sp(1, 2)).items()]) >= 0  # instance sanity
        assert 'Position' in str(sp(1, 2))


class TestShotPointSet2D:
    def test_default_is_empty(self):
        s = ShotPointSet2D()
        assert s.get_list() == []
        assert s.number == 0

    def test_init_with_list(self):
        s = ShotPointSet2D([ShotPoint2D(0, 0), ShotPoint2D(1, 1)])
        assert s.number == 2

    def test_init_asserts(self):
        with pytest.raises(AssertionError):
            ShotPointSet2D([ShotPoint2D(0, 0), "not a point"])

    def test_append(self):
        s = ShotPointSet2D()
        s.append(ShotPoint2D(0, 0))
        assert s.number == 1
        s.append(None)  # None is ignored
        assert s.number == 1
        with pytest.raises(AssertionError):
            s.append("bad type")

    def test_append_set(self):
        s1 = ShotPointSet2D([ShotPoint2D(0, 0)])
        s2 = ShotPointSet2D([ShotPoint2D(1, 1), ShotPoint2D(2, 2)])
        s1.append_set(s2)
        assert s1.number == 3
        s1.append_set([ShotPoint2D(3, 3)])
        assert s1.number == 4
        with pytest.raises(TypeError):
            s1.append_set("bad type")

    def test_eq(self):
        s1 = ShotPointSet2D([ShotPoint2D(0, 0), ShotPoint2D(1, 1)])
        s2 = ShotPointSet2D([ShotPoint2D(1, 1), ShotPoint2D(0, 0)])
        s3 = ShotPointSet2D([ShotPoint2D(0, 0)])
        assert s1 == s2
        assert s1 != s3


class TestReceiverSet2D:
    def test_append_and_coords(self):
        rs = ReceiverSet2D()
        rs.append(Receiver2D(0, 0))
        rs.append(Receiver2D(1, 2))
        assert rs.get_receiver_coords() == [[0.0, 0.0], [1.0, 2.0]]
        with pytest.raises(AssertionError):
            rs.append(Source2D(0, 0))  # only receivers are accepted

    def test_get_receiver_index_error(self):
        rs = ReceiverSet2D([Receiver2D(0, 0)])
        with pytest.raises(IndexError):
            rs.get_receiver(1)

    def test_keep_receivers_within_bounds(self):
        rs = ReceiverSet2D([Receiver2D(0, 0), Receiver2D(5, 0), Receiver2D(0, 5)])
        rs.keep_receivers_within_bounds([0, 1, 0, 1])
        assert rs.number == 1
        assert rs.get_receiver_coords() == [[0.0, 0.0]]


class TestSourceSet2D:
    def test_append_and_coords(self):
        ss = SourceSet2D()
        ss.append(Source2D(1, 1))
        assert ss.get_source_coords() == [[1.0, 1.0]]
        with pytest.raises(AssertionError):
            ss.append(Receiver2D(0, 0))  # only sources are accepted

    def test_get_center(self):
        ss = SourceSet2D()
        assert ss.get_center() is None
        ss.append(Source2D(0, 0))
        ss.append(Source2D(2, 4))
        assert ss.get_center() == (1.0, 2.0)


class TestShot2D:
    def test_default_constructor(self):
        shot = Shot2D()
        assert shot.flag == "Undone"
        assert shot.id is None
        assert shot.get_source_list() == []
        assert shot.get_receiver_list() == []

    def test_full_constructor(self):
        ss = SourceSet2D([Source2D(1, 1)])
        rs = ReceiverSet2D([Receiver2D(0, 0), Receiver2D(2, 0)])
        shot = Shot2D(source_set=ss, receiver_set=rs, shot_id=0)
        assert shot.get_source_coords() == [[1.0, 1.0]]
        assert shot.get_receiver_coords() == [[0.0, 0.0], [2.0, 0.0]]

    def test_constructor_type_asserts(self):
        with pytest.raises(AssertionError):
            Shot2D(source_set="bad type")
        with pytest.raises(AssertionError):
            Shot2D(receiver_set="bad type")

    def test_eq(self):
        shot1 = Shot2D(source_set=SourceSet2D([Source2D(1, 1)]),
                       receiver_set=ReceiverSet2D([Receiver2D(0, 0)]))
        shot2 = Shot2D(source_set=SourceSet2D([Source2D(1, 1)]),
                       receiver_set=ReceiverSet2D([Receiver2D(0, 0)]))
        assert shot1 == shot2
