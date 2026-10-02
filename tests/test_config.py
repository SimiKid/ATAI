from atai_agent import config


def test_default_paths_point_inside_project():
    assert (config.PROJECT_ROOT / "atai_agent").is_dir()
    assert config.CACHE_DIR.is_relative_to(config.PROJECT_ROOT)
