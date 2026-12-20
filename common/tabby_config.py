import pathlib
from inspect import getdoc
from os import getenv
from textwrap import dedent
from typing import Optional

from loguru import logger
from pydantic import BaseModel
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.scalarstring import PreservedScalarString

from common.config_models import (
    BaseConfigModel,
    DraftModelConfig,
    ModelConfig,
    TabbyConfigModel,
)
from common.logger import set_console_timestamps
from common.utils import deep_merge_dicts, filter_none_values, unwrap

yaml = YAML(typ=["rt", "safe"])


# Model and draft options that are not properties of one model load, so an
# inline load isn't expected to inherit them
_SERVER_LEVEL_MODEL_KEYS = {
    "model_dir",
    "model_name",
    "inline_model_loading",
    "use_as_default",
    "use_dummy_models",
    "dummy_model_names",
}
_SERVER_LEVEL_DRAFT_KEYS = {"draft_model_dir"}


def _is_default(model_cls, key: str, value) -> bool:
    """Whether a config value equals the field's default (unknown keys never do)."""

    field = model_cls.model_fields.get(key)
    if field is None:
        return False
    return value == field.get_default(call_default_factory=True)


def inline_loading_warnings(merged: dict) -> list[str]:
    """
    Options in the config's model and draft_model sections only apply to the
    model loaded at startup. A model loaded by request (inline loading) gets its
    options from the model folder's tabby_config.yml and from the keys named in
    use_as_default, and the built-in defaults otherwise, which for context and
    cache size means the model's native maximum. Say so when inline loading is
    on and the config sets options that would be skipped that way.
    """

    # The merged dict holds what the file, environment and arguments actually
    # set (validators fill in more on the model, so its fields_set is no guide)
    model = unwrap(merged.get("model"), {})
    if not model.get("inline_model_loading"):
        return []

    # An option set to its default value is skipped without effect
    inherited = set(unwrap(model.get("use_as_default"), []))
    skipped = sorted(
        key
        for key in set(model) - _SERVER_LEVEL_MODEL_KEYS - inherited
        if not _is_default(ModelConfig, key, model[key])
    )
    draft = unwrap(merged.get("draft_model"), {})
    skipped_draft = sorted(
        key
        for key in set(draft) - _SERVER_LEVEL_DRAFT_KEYS - inherited
        if not _is_default(DraftModelConfig, key, draft[key])
    )
    if not skipped and not skipped_draft:
        return []

    listed = ", ".join(skipped + [f"draft_model.{key}" for key in skipped_draft])
    message = (
        "Models loaded by request ignore these options unless they are in "
        f"model.use_as_default or the model's tabby_config.yml: {listed} "
        "(max_seq_len and cache_size then default to the model's native context "
        "length)."
    )
    if not model.get("model_name"):
        message += " No model_name is set, so they currently apply to nothing."
    return [message]


class TabbyConfig(TabbyConfigModel):
    # Persistent defaults
    # TODO: make this pydantic?
    model_defaults: dict = {}
    draft_model_defaults: dict = {}

    def load(self, arguments: Optional[dict] = None):
        """Synchronously loads the global application config"""

        # config is applied in order of items in the list
        arguments_dict = unwrap(arguments, {})
        configs = [self._from_environment(), self._from_args(arguments_dict)]

        # If actions aren't present, also look from the file
        # TODO: Change logic if file loading requires actions in the future
        if not arguments_dict.get("actions"):
            configs.insert(0, self._from_file(pathlib.Path("config.yml")))

        # Remove None (aka unset) values from the configs and merge them together
        # This should be less expensive than pruning the entire merged dictionary
        configs = filter_none_values(configs)
        merged_config = deep_merge_dicts(*configs)

        # Validate and update config
        merged_config_model = TabbyConfigModel.model_validate(merged_config)
        for field in TabbyConfigModel.model_fields.keys():
            value = getattr(merged_config_model, field)
            setattr(self, field, value)

        # Before anything below logs, so the config's own warnings are
        # formatted the way it asks
        set_console_timestamps(self.logging.log_timestamps)

        # Set model defaults dict once to prevent on-demand reconstruction
        # TODO: clean this up a bit
        for field in self.model.use_as_default:
            if hasattr(self.model, field):
                self.model_defaults[field] = getattr(config.model, field)
            elif hasattr(self.draft_model, field):
                self.draft_model_defaults[field] = getattr(config.draft_model, field)
            else:
                logger.error(f"invalid item {field} in config option `model.use_as_default`")

        for message in inline_loading_warnings(merged_config):
            logger.warning(message)

    def _from_file(self, config_path: pathlib.Path):
        """loads config from a given file path"""

        legacy = False
        cfg = {}

        # try loading from file
        try:
            with open(str(config_path.resolve()), "r", encoding="utf8") as config_file:
                cfg = yaml.load(config_file)

                # NOTE: Remove migration wrapper after a period of time
                # load legacy config files

                # Model config migration
                model_cfg = unwrap(cfg.get("model"), {})

                if model_cfg.get("draft"):
                    legacy = True
                    cfg["draft_model"] = model_cfg["draft"]

                if model_cfg.get("lora"):
                    legacy = True
                    cfg["lora"] = model_cfg["lora"]

                # Logging config migration
                # This will catch the majority of legacy config files
                logging_cfg = unwrap(cfg.get("logging"), {})
                unmigrated_log_keys = [
                    key for key in logging_cfg.keys() if not key.startswith("log_")
                ]
                if unmigrated_log_keys:
                    legacy = True
                    for key in unmigrated_log_keys:
                        cfg["logging"][f"log_{key}"] = cfg["logging"][key]
                        del cfg["logging"][key]
        except FileNotFoundError:
            logger.info(f"The '{config_path.name}' file cannot be found")
        except Exception as exc:
            logger.error(
                f"The YAML config from '{config_path.name}' couldn't load because of "
                f"the following error:\n\n{exc}"
            )

        if legacy:
            logger.warning("Legacy config.yml file detected. Attempting auto-migration.")

            # Create a temporary base config model
            new_cfg = TabbyConfigModel.model_validate(cfg)

            backup_path = pathlib.Path(f"{config_path}.bak")
            backed_up = False
            try:
                # Unlike rename, replace also overwrites an old backup on Windows
                config_path.replace(backup_path)
                backed_up = True
                generate_config_file(model=new_cfg, filename=config_path)
                logger.info(
                    "Auto-migration successful. "
                    'The old configuration is stored in "config.yml.bak".'
                )
            except Exception as e:
                logger.error(
                    f"Auto-migration failed because of: {e}\n\n"
                    "Reverted all changes.\n"
                    "Either fix your config.yml and restart or\n"
                    "Delete your old YAML file and create a new "
                    'config by copying "config_sample.yml" to "config.yml".'
                )

                # Restore the old config only if the original was actually moved
                if backed_up:
                    config_path.unlink(missing_ok=True)
                    backup_path.replace(config_path)

                # Don't use the partially loaded config
                logger.warning("Starting with no config loaded.")
                return {}

        return unwrap(cfg, {})

    def _from_args(self, args: dict):
        """loads config from the provided arguments"""
        cfg = {}

        config_override = args.get("config", {}).get("config", None)
        if config_override:
            logger.info(f"Using config file {config_override}")
            cfg = self._from_file(pathlib.Path(config_override))
            return cfg  # Return early if loading from file

        for key in TabbyConfigModel.model_fields.keys():
            override = args.get(key)
            if override:
                cfg[key] = override

        return cfg

    def _from_environment(self):
        """loads configuration from environment variables"""

        cfg = {}

        for field_name in TabbyConfigModel.model_fields.keys():
            section_config = {}
            for sub_field_name in getattr(TabbyConfigModel(), field_name).model_fields.keys():
                setting = getenv(f"TABBY_{field_name}_{sub_field_name}".upper(), None)
                if setting is not None:
                    section_config[sub_field_name] = setting

            cfg[field_name] = section_config

        return cfg


# Create an empty instance of the config class
config: TabbyConfig = TabbyConfig()


def generate_config_file(
    model: BaseModel = None,
    filename: str = "config_sample.yml",
) -> None:
    """Creates a config.yml file from Pydantic models."""

    schema = unwrap(model, TabbyConfigModel())
    preamble = """
    # Sample YAML file for configuration.
    # Comment and uncomment values as needed.
    # Every value has a default within the application.
    # This file serves to be a drop in for config.yml

    # Unless specified in the comments, DO NOT put these options in quotes!
    # You can use https://www.yamllint.com/ if you want to check your YAML formatting.\n
    """

    yaml_content = pydantic_model_to_yaml(schema)

    with open(filename, "w") as f:
        f.write(dedent(preamble).lstrip())
        yaml.dump(yaml_content, f)


def pydantic_model_to_yaml(model: BaseModel, indentation: int = 0) -> CommentedMap:
    """
    Recursively converts a Pydantic model into a CommentedMap,
    with descriptions as comments in YAML.
    """

    # Create a CommentedMap to hold the output data
    yaml_data = CommentedMap()

    # Loop through all fields in the model
    iteration = 1
    for field_name, field_info in model.model_fields.items():
        # Get the inner pydantic model
        value = getattr(model, field_name)

        if isinstance(value, BaseConfigModel):
            # If the field is another Pydantic model

            if not value._metadata.include_in_config:
                continue

            yaml_data[field_name] = pydantic_model_to_yaml(value, indentation=indentation + 2)
            comment = getdoc(value)
        elif isinstance(value, list) and len(value) > 0:
            # If the field is a list

            yaml_list = CommentedSeq()
            if isinstance(value[0], BaseModel):
                # If the field is a list of Pydantic models
                # Do not add comments for these items

                for item in value:
                    yaml_list.append(pydantic_model_to_yaml(item, indentation=indentation + 2))
            else:
                # If the field is a normal list, prefer the YAML flow style

                yaml_list.fa.set_flow_style()
                yaml_list += [
                    PreservedScalarString(element) if isinstance(element, str) else element
                    for element in value
                ]

            yaml_data[field_name] = yaml_list
            comment = field_info.description
        else:
            # Otherwise, just assign the value

            yaml_data[field_name] = value
            comment = field_info.description

        if comment:
            # Add a newline to every comment but the first one
            if iteration != 1:
                comment = f"\n{comment}"

            yaml_data.yaml_set_comment_before_after_key(
                field_name, before=comment, indent=indentation
            )

        # Increment the iteration counter
        iteration += 1

    return yaml_data
