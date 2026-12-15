def test_package_imports_and_has_version():
    import entropy

    assert entropy.__version__.startswith("2.")
