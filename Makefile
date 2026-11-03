PYTHON ?= python3
PROJECT_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

.PHONY: check test context site site-assets

site:
	$(PYTHON) $(PROJECT_ROOT)/scripts/build_site.py

site-assets:
	$(PYTHON) $(PROJECT_ROOT)/scripts/render_site_assets.py

context:
	$(PYTHON) $(PROJECT_ROOT)/scripts/gen-context.py

check:
	$(PYTHON) $(PROJECT_ROOT)/scripts/validate-bootstrap.py --check-context
	$(PYTHON) $(PROJECT_ROOT)/scripts/check-protocol-integrity.py
	$(PYTHON) $(PROJECT_ROOT)/scripts/build_site.py --check
	$(PYTHON) $(PROJECT_ROOT)/scripts/site_checks.py
	$(PYTHON) $(PROJECT_ROOT)/scripts/check_site_canon.py
	$(PYTHON) $(PROJECT_ROOT)/scripts/check_site_prose.py
	$(PYTHON) $(PROJECT_ROOT)/scripts/build_site_surfaces.py
	for f in $(PROJECT_ROOT)/contracts/site/*.icp.json; do $(PYTHON) $(PROJECT_ROOT)/scripts/validate-interaction-contract.py $$f || exit 1; done

test:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$(PROJECT_ROOT)/src $(PYTHON) -m unittest discover -s $(PROJECT_ROOT)/tests -v
