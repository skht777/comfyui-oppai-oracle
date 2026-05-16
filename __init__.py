from .nodes import OppaiOracleTagger

NODE_CLASS_MAPPINGS = {
    "OppaiOracleTagger": OppaiOracleTagger,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "OppaiOracleTagger": "OppaiOracle Tagger",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
