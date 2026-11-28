"""Edit > Select Plugins (``Plugin/mlrPlugin.m``; DefaultPlugin.m adds the item) and the plugins
the GUI loads at start.

MATLAB's mlrPlugin lists the plugin directories (``mrLoadRet/Plugin/<Name>/<Name>Plugin.m`` and
those under the 'pluginPaths' preference), shows a checkbox per plugin, keeps the names chosen in
the cellstr preference 'selectedPlugins' (``~/.mrDefaults.mat``) and installs them when a view
opens: a change takes effect after a restart. Here a plugin is a module
``mrpytools.plugins.<name>`` (plugins/registry.py :func:`available_plugins`), which
:func:`load_selected_plugins` imports before the main window is built (gui/app.py).

The preference is shared with MATLAB, so the two programs read the same names:

* ``Default`` and ``GLM_v2`` (:data:`BUILT_IN`) are built into the port -- mrPyTools is
  mrLoadRet as modified by GLM_v2 -- and always on: shown, not choosable, and never added to or
  removed from the preference.
* another name is the Python plugin module of the same name if there is one: a checkbox, and
  ticking or unticking it adds or removes that name (so the same plugin in MATLAB, if MATLAB has
  one of that name, follows the choice: one preference, one meaning per name). mlrAnatomy
  (plugins/mlrAnatomy.py) is one: MATLAB's plugin of that name, ported.
* every other name in the preference -- a MATLAB plugin that is not ported (pRF, gru, ...) --
  is shown as not ported and kept in the preference as it is, in its place.

What is written is always a cellstr of plugin names (letters, digits and underscores; MATLAB's
``{}`` when there are none): mlrPlugin brace-indexes the preference (a char array would break
every start of mrLoadRet) and ignores names it has no plugin directory for (a Python-only
plugin is harmless to it; MATLAB's own Select Plugins dialog drops such names, as it drops any
name it does not list). The file is written only when the selection changed, and only the
preference changes in it (core/prefs.py :func:`~mrpytools.core.prefs.save_prefs`).
"""

from __future__ import annotations

import logging

import numpy as np

from ..core.mlr import mlr
from ..core.prefs import cellstr, get_pref, reread_pref, set_pref
from ..io.matfile import is_empty

__all__ = ["BUILT_IN", "DIALOG_TITLE", "RESTART_MESSAGE", "selected_plugins", "plugin_choices",
           "plugins_dialog_info", "merge_selection", "select_plugins", "plugins_to_load",
           "load_selected_plugins"]

log = logging.getLogger("mrpytools.plugins")

#: MATLAB plugins built into the port, with what they bring (always on).
BUILT_IN = {"Default": "The Select Plugins menu item (built into mrPyTools)",
            "GLM_v2": "mrLoadRet's window and menus as GLM_v2 modifies them (mrPyTools is "
                      "built this way)"}
#: mlrPlugin's dialog title.
DIALOG_TITLE = "Choose plugins you wish to install"
#: mlrPlugin's warning after a change (mrWarnDlg).
RESTART_MESSAGE = ("(mlrPlugin) Restart of MLR is required for change in plugin list to take "
                   "effect")
_BUILT_IN_TEXT = "built in (always on)"
_NOT_PORTED_TEXT = "MATLAB plugin, not ported (kept selected for MATLAB)"


def _names(value) -> list:
    """The preference's value as a list of names: '' or [] (mrGetPref's default) -> [], a cell
    -> its strings in MATLAB's order, a lone string -> [it] (MATLAB itself would fail on a char
    array; reading one as a name is the useful reading). Non-strings are dropped."""
    if value is None or (isinstance(value, str) and value == ""):
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, np.ndarray):
        items = list(value.ravel(order="F")) if value.dtype == object else []
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = []
    return [str(x) for x in items if isinstance(x, str)]


def selected_plugins() -> list:
    """mrGetPref('selectedPlugins') as a list of names, in the preference's order."""
    value = get_pref("selectedPlugins")
    return [] if is_empty(value) else _names(value)


def plugin_choices(selected=None, available=None) -> list:
    """The rows of the dialog, in order: ``(name, kind, value, help)`` with ``kind`` 'builtin'
    (Default and GLM_v2: always on), 'python' (a plugin module of the port: ``value`` True when
    selected) or 'notported' (a name in the preference with no plugin here: a MATLAB plugin not
    ported, kept as it is). ``selected``: the preference's names (default: the preference);
    ``available``: {name: help} of the plugin modules (default: plugins/registry.py
    available_plugins)."""
    from ..plugins.registry import available_plugins
    selected = selected_plugins() if selected is None else list(selected)
    available = available_plugins() if available is None else dict(available)
    rows = [(name, "builtin", True, text) for name, text in BUILT_IN.items()]
    for name, text in available.items():
        if name not in BUILT_IN:
            rows.append((name, "python", name in selected, text))
    seen = set(BUILT_IN) | set(available)
    for name in selected:
        if name not in seen:
            seen.add(name)
            rows.append((name, "notported", False,
                         f"{name} is a MATLAB plugin that mrPyTools does not have. It stays in "
                         "the selectedPlugins preference, so MATLAB keeps installing it."))
    return rows


def plugins_dialog_info(rows) -> tuple:
    """``(paramsInfo, defaults)`` of the dialog for :func:`plugin_choices` rows: a checkbox per
    plugin module, as mlrPlugin's (with its help as the tooltip); the built-in and the not-ported
    plugins as text rows."""
    info, defaults = [], {}
    for name, kind, value, text in rows:
        if kind == "python":
            info.append([name, bool(value), "type=checkbox", text])
            defaults[name] = 1 if value else 0
        else:
            label = _BUILT_IN_TEXT if kind == "builtin" else _NOT_PORTED_TEXT
            info.append([name, label, "type=statictext", text])
    return info, defaults


def merge_selection(previous, available, chosen) -> list:
    """The new selectedPlugins: the ``previous`` names with every name that is not one of the
    ``available`` plugin modules kept as it is and where it is (the built-in Default and GLM_v2,
    MATLAB's plugins that are not ported, unknown names -- MATLAB must not lose them), an
    available plugin kept only if it is ``chosen``, and the chosen plugins that were not
    selected appended, in ``available``'s order."""
    available = list(available)
    chosen = set(chosen)
    out = []
    for name in previous:
        if name in available and name not in BUILT_IN:
            if name in chosen and name not in out:
                out.append(name)
        else:
            out.append(name)
    for name in available:
        if name in chosen and name not in out and name not in BUILT_IN:
            out.append(name)
    return out


def select_plugins(v=None):
    """Edit > Select Plugins (DefaultPlugin's selectPlugins -> mlrPlugin with no view): the
    plugin dialog; on OK the selection is stored in the selectedPlugins preference (written into
    ``~/.mrDefaults.mat`` only if it changed) and, if it changed, mlrPlugin's warning that a
    restart is needed. The selection shown and changed is the one in the file now (core/prefs.py
    reread_pref): MATLAB may have saved another since this program read the file, and the names
    written back are computed from it. Returns the new list of names, or None if cancelled.
    Without a GUI the dialog answers with the current selection (nothing changes). Raises
    PrefsFileError when the file cannot be read completely (nothing changes then)."""
    from ..plugins.registry import available_plugins
    reread_pref("selectedPlugins")
    previous = selected_plugins()
    available = available_plugins()
    rows = plugin_choices(previous, available)
    info, defaults = plugins_dialog_info(rows)
    params = mlr.ui.params_dialog(DIALOG_TITLE, info, defaults, modal=True)
    if params is None:
        return None
    chosen = [name for name, kind, _, _ in rows if kind == "python" and params.get(name)]
    new = merge_selection(previous, [n for n, k, _, _ in rows if k == "python"], chosen)
    if new != previous:
        set_pref("selectedPlugins", cellstr(new), save=True)
        mlr.warn(RESTART_MESSAGE)
    return new


def plugins_to_load(selected=None, available=None) -> list:
    """The plugin modules the selection names (default: the preference), in its order: names
    that are plugins of the port, not Default or GLM_v2 (built in) and not MATLAB's plugins that
    are not ported."""
    from ..plugins.registry import available_plugins
    selected = selected_plugins() if selected is None else list(selected)
    available = available_plugins() if available is None else available
    out = []
    for name in selected:
        if name in available and name not in BUILT_IN and name not in out:
            out.append(name)
    return out


def load_selected_plugins() -> list:
    """mlrPlugin(v) at the start of the GUI: import the selected plugin modules (plugins/
    registry.py load_plugins), each reported as MATLAB does ('(mlrPlugin) Installing plugin
    <name>'). A plugin that fails to import is reported with its traceback (the log and stderr:
    the window is not up yet) and left out; the window opens without it. The not-ported MATLAB
    plugins of the selection are named in the log. Returns the names loaded. Never raises."""
    from ..core.ui import report_error
    from ..plugins.registry import available_plugins, load_plugins
    try:
        selected = selected_plugins()
        available = available_plugins()
    except Exception as e:  # noqa: BLE001
        report_error(e, "(mlrPlugin) Could not read the selected plugins:")
        return []
    missing = [n for n in selected if n not in available and n not in BUILT_IN]
    if missing:
        log.info("(mlrPlugin) Not ported to mrPyTools, not installed: %s", ", ".join(missing))
    loaded = []
    for name in plugins_to_load(selected, available):
        mlr.disp(f"(mlrPlugin) Installing plugin {name}")
        try:
            load_plugins([name])
        except Exception as e:  # noqa: BLE001
            report_error(e, f"(mlrPlugin) Could not install plugin {name}:")
            continue
        loaded.append(name)
    return loaded
