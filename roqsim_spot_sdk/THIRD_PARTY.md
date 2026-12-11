# Third-party software

This package ships no third-party code, model or asset. It **depends on** software that is not
roqsim's and not open source:

## Boston Dynamics Spot SDK -- `bosdyn-api` (required), `bosdyn-client` (tests, example)

- **What:** the Python packages of Boston Dynamics' Spot SDK, installed from PyPI as dependencies:
  `bosdyn-api` (the protobuf messages and gRPC service stubs this server implements) and, for the
  tests and `roqsim_spot_sdk.examples`, `bosdyn-client` and `bosdyn-core`.
- **Release written against:** 5.2.0 (`bosdyn-api>=5.2,<5.3`); source
  https://github.com/boston-dynamics/spot-sdk at `04537ddafe0641d1751af3eb9e76cb785fc18594`.
- **Licence:** Boston Dynamics Software Development Kit License (20191101-BDSDK-SL), the `LICENSE` of
  that repository (unchanged since `e72e37cbfc727332ce4ded8602111b9b9d12e1a8`). It is proprietary:
  downloading, reproducing, distributing or using the SDK constitutes accepting it.
- **Condition 2(c), the one this package relies on:** "The SDK Software is licensed solely and
  exclusively for use with products offered for sale by Boston Dynamics, Inc. ("BD Products"). Use of
  the SDK Software with simulators and emulators is not prohibited so long as it is a software based
  simulation / emulation. Use with any other hardware is strictly prohibited." roqsim is a software
  based simulation.
- **Condition 2(d):** the licence forbids using Boston Dynamics' name or trademarks to endorse or
  promote a product without consent. roqsim is not affiliated with, sponsored or endorsed by Boston
  Dynamics; "Spot" names the robot this simulation models, and nothing here carries Boston Dynamics'
  logo.
- **Condition 2(a):** any *distribution* of the SDK must include the licence. This repository does
  not distribute it -- nothing of the SDK is copied into roqsim, the service stubs are imported from
  the installed `bosdyn-api` -- and the container images leave this package out
  (`container/packages.py`), so they carry no SDK either. Whoever redistributes an environment with
  the `bosdyn-*` packages installed redistributes the SDK and must include its licence.
