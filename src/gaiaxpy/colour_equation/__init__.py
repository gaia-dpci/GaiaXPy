"""Apply the bundled DR3 colour equations to standardised synthetic photometry.

These equations adjust the JKC Std U and SDSS Std u magnitudes and recalculate
the corresponding fluxes and flux errors. generate applies them automatically
for the supported DR3 systems. DR4 standardisation is handled separately by
the generator's polynomial-standardisation step.
"""
