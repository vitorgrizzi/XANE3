from src.data.make_splits import parse_cache_stem


def test_parse_fixed_cache_stem():
    parsed = parse_cache_stem(
        "data_rmax5.0_emin-7.0_emax40.0_e100_per_element_e0in"
    )

    assert parsed["r_max"] == 5.0
    assert parsed["emin"] == -7.0
    assert parsed["emax"] == 40.0
    assert parsed["num_energy_points"] == 100
    assert parsed["energy_grid_mode"] == "fixed"
    assert parsed["spectrum_normalization"] == "per_element"
    assert parsed["require_e0_in_grid"] is True


def test_parse_native_cache_stem():
    parsed = parse_cache_stem("data_rmax5.0_native_e180_per_element_e0in")

    assert parsed["r_max"] == 5.0
    assert parsed["num_energy_points"] == 180
    assert parsed["energy_grid_mode"] == "native"
    assert parsed["spectrum_normalization"] == "per_element"
    assert parsed["require_e0_in_grid"] is True
