import pytest
import numpy as np

from battleship_env.ship_shapes import (
    FLEET_ORDER,
    INITIAL_REMAINING_SIZES,
    ORIENTATION_TURNS,
    SHIP_TYPES,
    T_UP_SHAPE,
    Z_UP_SHAPE,
    _rotate_shape,
    get_ship_bounding_box,
    get_ship_coords,
)


class TestConstants:
    def test_orientation_turns(self):
        assert ORIENTATION_TURNS == {"U": 0, "R": 1, "D": 2, "L": 3}

    def test_t_up_shape(self):
        expected = np.array([[0, 1], [1, 0], [1, 1], [1, 2]], dtype=np.int32)
        np.testing.assert_array_equal(T_UP_SHAPE, expected)

    def test_z_up_shape(self):
        expected = np.array(
            [[0, 0], [1, 0], [2, 0], [2, 1], [3, 0], [3, 1], [4, 1]],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(Z_UP_SHAPE, expected)

    def test_fleet_order_length(self):
        assert len(FLEET_ORDER) == 10

    def test_fleet_order_composition(self):
        from collections import Counter
        counts = Counter(FLEET_ORDER)
        assert counts["Submarine"] == 2
        assert counts["Destroyer"] == 3
        assert counts["Battleship"] == 3
        assert counts["Carrier"] == 2

    def test_initial_remaining_sizes(self):
        assert INITIAL_REMAINING_SIZES == [2, 2, 3, 3, 3, 4, 4, 4, 7, 7]
        assert len(INITIAL_REMAINING_SIZES) == 10

    def test_ship_types_keys(self):
        assert set(SHIP_TYPES.keys()) == {
            "Submarine", "Destroyer", "Battleship", "Carrier"
        }

    def test_ship_type_sizes(self):
        assert SHIP_TYPES["Submarine"]["size"] == 2
        assert SHIP_TYPES["Destroyer"]["size"] == 3
        assert SHIP_TYPES["Battleship"]["size"] == 4
        assert SHIP_TYPES["Carrier"]["size"] == 7

    def test_ship_type_counts(self):
        assert SHIP_TYPES["Submarine"]["count"] == 2
        assert SHIP_TYPES["Destroyer"]["count"] == 3
        assert SHIP_TYPES["Battleship"]["count"] == 3
        assert SHIP_TYPES["Carrier"]["count"] == 2

    def test_ship_type_orientations(self):
        assert set(SHIP_TYPES["Submarine"]["orientations"]) == {"H", "V"}
        assert set(SHIP_TYPES["Destroyer"]["orientations"]) == {"H", "V"}
        assert set(SHIP_TYPES["Battleship"]["orientations"]) == {"U", "R", "D", "L"}
        assert set(SHIP_TYPES["Carrier"]["orientations"]) == {"U", "R", "D", "L"}

    def test_total_fleet_cells(self):
        total = sum(
            SHIP_TYPES[name]["size"] * SHIP_TYPES[name]["count"]
            for name in SHIP_TYPES
        )
        assert total == 39


class TestRotateShape:

    def test_t_shape_up_identity(self):
        result = _rotate_shape(T_UP_SHAPE, "U")
        expected = np.array([[0, 1], [1, 0], [1, 1], [1, 2]], dtype=np.int32)
        np.testing.assert_array_equal(result, expected)

    def test_t_shape_right(self):
        result = _rotate_shape(T_UP_SHAPE, "R")
        coords_set = {tuple(row) for row in result.tolist()}
        expected_set = {(0, 0), (1, 0), (1, 1), (2, 0)}
        assert coords_set == expected_set

    def test_t_shape_down(self):
        result = _rotate_shape(T_UP_SHAPE, "D")
        coords_set = {tuple(row) for row in result.tolist()}

        expected_set = {(0, 0), (0, 1), (0, 2), (1, 1)}
        assert coords_set == expected_set

    def test_t_shape_left(self):
        result = _rotate_shape(T_UP_SHAPE, "L")
        coords_set = {tuple(row) for row in result.tolist()}
        # Visual Left:    b      (col 1, rows 0-2)
        #                 bb     (cols 0-1, row 1)
        #                 b
        expected_set = {(0, 1), (1, 0), (1, 1), (2, 1)}
        assert coords_set == expected_set

    def test_z_shape_up_identity(self):
        result = _rotate_shape(Z_UP_SHAPE, "U")
        expected = np.array(
            [[0, 0], [1, 0], [2, 0], [2, 1], [3, 0], [3, 1], [4, 1]],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(result, expected)

    def test_z_shape_all_orientations_have_7_cells(self):
        for orient in ["U", "R", "D", "L"]:
            result = _rotate_shape(Z_UP_SHAPE, orient)
            assert len(result) == 7, f"Carrier {orient} should have 7 cells"

    def test_rotation_normalize_min_row_col_zero(self):
        """After rotation, min row and min col must both be 0."""
        for orient in ["U", "R", "D", "L"]:
            result = _rotate_shape(T_UP_SHAPE, orient)
            assert result[:, 0].min() == 0, f"min row not 0 for T orient={orient}"
            assert result[:, 1].min() == 0, f"min col not 0 for T orient={orient}"
            result = _rotate_shape(Z_UP_SHAPE, orient)
            assert result[:, 0].min() == 0, f"min row not 0 for Z orient={orient}"
            assert result[:, 1].min() == 0, f"min col not 0 for Z orient={orient}"



class TestGetShipCoordsTaskSpec:
    def test_battleship_up_at_origin(self):
        coords = get_ship_coords("Battleship", 0, 0, "U")
        assert set(coords) == {(0, 1), (1, 0), (1, 1), (1, 2)}

    def test_carrier_up_at_origin(self):
        coords = get_ship_coords("Carrier", 0, 0, "U")
        assert len(coords) == 7
        assert set(coords) == {
            (0, 0), (1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 1)
        }

    def test_submarine_h_at_origin(self):
        assert get_ship_coords("Submarine", 0, 0, "H") == [(0, 0), (0, 1)]

    def test_destroyer_v_at_origin(self):
        assert get_ship_coords("Destroyer", 0, 0, "V") == [(0, 0), (1, 0), (2, 0)]


class TestRectangleShips:

    def test_submarine_h_size(self):
        coords = get_ship_coords("Submarine", 0, 0, "H")
        assert len(coords) == 2

    def test_submarine_h_shape(self):
        coords = get_ship_coords("Submarine", 0, 0, "H")
        assert coords == [(0, 0), (0, 1)]

    def test_submarine_h_offset(self):
        coords = get_ship_coords("Submarine", 3, 4, "H")
        assert coords == [(3, 4), (3, 5)]

    def test_submarine_v_size(self):
        coords = get_ship_coords("Submarine", 0, 0, "V")
        assert len(coords) == 2

    def test_submarine_v_shape(self):
        coords = get_ship_coords("Submarine", 0, 0, "V")
        assert coords == [(0, 0), (1, 0)]

    def test_submarine_v_offset(self):
        coords = get_ship_coords("Submarine", 5, 7, "V")
        assert coords == [(5, 7), (6, 7)]


    def test_destroyer_h_size(self):
        coords = get_ship_coords("Destroyer", 0, 0, "H")
        assert len(coords) == 3

    def test_destroyer_h_shape(self):
        coords = get_ship_coords("Destroyer", 0, 0, "H")
        assert coords == [(0, 0), (0, 1), (0, 2)]

    def test_destroyer_h_offset(self):
        coords = get_ship_coords("Destroyer", 2, 3, "H")
        assert coords == [(2, 3), (2, 4), (2, 5)]

    def test_destroyer_v_size(self):
        coords = get_ship_coords("Destroyer", 0, 0, "V")
        assert len(coords) == 3

    def test_destroyer_v_shape(self):
        coords = get_ship_coords("Destroyer", 0, 0, "V")
        assert coords == [(0, 0), (1, 0), (2, 0)]

    def test_destroyer_v_offset(self):
        coords = get_ship_coords("Destroyer", 1, 2, "V")
        assert coords == [(1, 2), (2, 2), (3, 2)]


class TestShapedShipsOffset:
    def test_battleship_u_offset(self):
        coords = get_ship_coords("Battleship", 5, 3, "U")
        assert set(coords) == {(5, 4), (6, 3), (6, 4), (6, 5)}

    def test_battleship_r_offset(self):
        coords = get_ship_coords("Battleship", 2, 1, "R")
        assert set(coords) == {(2, 1), (3, 1), (3, 2), (4, 1)}

    def test_battleship_d_offset(self):
        coords = get_ship_coords("Battleship", 1, 2, "D")
        assert set(coords) == {(1, 2), (1, 3), (1, 4), (2, 3)}

    def test_battleship_l_offset(self):
        coords = get_ship_coords("Battleship", 3, 4, "L")
        assert set(coords) == {(3, 5), (4, 4), (4, 5), (5, 5)}

    def test_carrier_u_offset(self):
        base = get_ship_coords("Carrier", 0, 0, "U")
        shifted = get_ship_coords("Carrier", 2, 3, "U")
        for (br, bc), (sr, sc) in zip(base, shifted):
            assert sr == br + 2 and sc == bc + 3

    def test_carrier_r_cell_count(self):
        coords = get_ship_coords("Carrier", 0, 0, "R")
        assert len(coords) == 7

    def test_carrier_d_cell_count(self):
        coords = get_ship_coords("Carrier", 0, 0, "D")
        assert len(coords) == 7

    def test_carrier_l_cell_count(self):
        coords = get_ship_coords("Carrier", 0, 0, "L")
        assert len(coords) == 7

    def test_battleship_all_sizes(self):
        for orient in ["U", "R", "D", "L"]:
            coords = get_ship_coords("Battleship", 0, 0, orient)
            assert len(coords) == 4, f"Battleship {orient} must have 4 cells"


class TestGetShipBoundingBox:
    def test_submarine_h(self):
        assert get_ship_bounding_box("Submarine", "H") == (1, 2)

    def test_submarine_v(self):
        assert get_ship_bounding_box("Submarine", "V") == (2, 1)

    def test_destroyer_h(self):
        assert get_ship_bounding_box("Destroyer", "H") == (1, 3)

    def test_destroyer_v(self):
        assert get_ship_bounding_box("Destroyer", "V") == (3, 1)

    def test_battleship_u(self):
        assert get_ship_bounding_box("Battleship", "U") == (2, 3)

    def test_battleship_r(self):
        assert get_ship_bounding_box("Battleship", "R") == (3, 2)

    def test_battleship_d(self):
        assert get_ship_bounding_box("Battleship", "D") == (2, 3)

    def test_battleship_l(self):
        assert get_ship_bounding_box("Battleship", "L") == (3, 2)

    def test_carrier_u(self):
        assert get_ship_bounding_box("Carrier", "U") == (5, 2)

    def test_carrier_r(self):
        assert get_ship_bounding_box("Carrier", "R") == (2, 5)

    def test_carrier_d(self):
        assert get_ship_bounding_box("Carrier", "D") == (5, 2)

    def test_carrier_l(self):
        assert get_ship_bounding_box("Carrier", "L") == (2, 5)



class TestErrors:
    def test_unknown_ship_type(self):
        with pytest.raises(KeyError):
            get_ship_coords("Cruiser", 0, 0, "H")

    def test_invalid_orientation_rectangle(self):
        with pytest.raises(ValueError, match="Invalid orientation"):
            get_ship_coords("Submarine", 0, 0, "U")

    def test_invalid_orientation_shaped(self):
        with pytest.raises(ValueError, match="Invalid orientation"):
            get_ship_coords("Battleship", 0, 0, "H")


class TestCarrierOrientationShapes:


    def test_carrier_right_rows_span(self):
        coords = get_ship_coords("Carrier", 0, 0, "R")
        rows = {r for r, c in coords}
        assert len(rows) == 2

    def test_carrier_down_cols_span(self):
        coords = get_ship_coords("Carrier", 0, 0, "D")
        cols = {c for r, c in coords}
        assert len(cols) == 2

    def test_carrier_up_rows_span(self):
        coords = get_ship_coords("Carrier", 0, 0, "U")
        rows = {r for r, c in coords}
        assert rows == {0, 1, 2, 3, 4}

    def test_carrier_left_rows_span(self):
        coords = get_ship_coords("Carrier", 0, 0, "L")
        rows = {r for r, c in coords}
        assert len(rows) == 2
