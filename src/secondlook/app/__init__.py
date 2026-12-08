"""SecondLook local application (``docs/API_CONTRACT.md``, ``docs/DECISIONS.md`` D44).

A thin local layer over the engine: the engine never imports this package. Only
``secondlook.app.server`` imports the web framework. Importing any module here loads no model.
"""

APP_VERSION = "0.1.0"
