import pytest

from kaggle_ml_agent.ml_tools import registry as reg


def test_register_and_lookup():
    @reg.register_tool("test_echo")
    def echo(x: int) -> int:
        return x

    assert reg.get_tool("test_echo")(3) == 3
    assert "test_echo" in reg.list_tools()


def test_duplicate_name_rejected():
    @reg.register_tool("test_dup")
    def a() -> None: ...

    with pytest.raises(ValueError):

        @reg.register_tool("test_dup")
        def b() -> None: ...
