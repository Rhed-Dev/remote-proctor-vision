"""IP geolocation behind a small provider protocol.

Real deployments would plug a MaxMind database or a commercial geo API into
:class:`GeoProvider`; the repository bundles :class:`StaticGeoProvider`, a
deterministic fixture table keyed by RFC 5737 documentation IPs, so tests and
the demo are fully offline and reproducible.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from importlib import resources
from typing import Protocol, runtime_checkable

from pydantic import Field

from .models import StrictModel

EARTH_RADIUS_KM = 6371.0


class GeoPoint(StrictModel):
    """A resolved IP location."""

    city: str
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)


@runtime_checkable
class GeoProvider(Protocol):
    """Anything that can resolve an IP address to a location."""

    def lookup(self, ip: str) -> GeoPoint | None:
        """Return the location of ``ip`` or ``None`` if unknown."""
        ...


def haversine_km(a: GeoPoint, b: GeoPoint) -> float:
    """Great-circle distance between two points in kilometres."""
    lat1, lon1 = math.radians(a.lat), math.radians(a.lon)
    lat2, lon2 = math.radians(b.lat), math.radians(b.lon)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


class StaticGeoProvider:
    """Deterministic ip -> location table; the test/demo ``GeoProvider``."""

    def __init__(self, table: Mapping[str, GeoPoint]) -> None:
        self._table: dict[str, GeoPoint] = dict(table)

    def lookup(self, ip: str) -> GeoPoint | None:
        return self._table.get(ip)

    def __len__(self) -> int:
        return len(self._table)

    @classmethod
    def bundled(cls) -> StaticGeoProvider:
        """Load the fixture table shipped inside the package."""
        path = resources.files("remote_proctor_vision").joinpath("data/geoip_fixture.csv")
        table: dict[str, GeoPoint] = {}
        with path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                table[row["ip"]] = GeoPoint(
                    city=row["city"], lat=float(row["lat"]), lon=float(row["lon"])
                )
        return cls(table)
