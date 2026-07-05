-- ============================================================
-- TAQA Copilot — reference/seed data
-- Safe to re-run: every INSERT is ON CONFLICT DO NOTHING.
-- ============================================================

BEGIN;

-- Morocco's 12 administrative regions
INSERT INTO regions (code, name) VALUES
    ('MA-01', 'Tanger-Tétouan-Al Hoceïma'),
    ('MA-02', 'L''Oriental'),
    ('MA-03', 'Fès-Meknès'),
    ('MA-04', 'Rabat-Salé-Kénitra'),
    ('MA-05', 'Béni Mellal-Khénifra'),
    ('MA-06', 'Casablanca-Settat'),
    ('MA-07', 'Marrakech-Safi'),
    ('MA-08', 'Drâa-Tafilalet'),
    ('MA-09', 'Souss-Massa'),
    ('MA-10', 'Guelmim-Oued Noun'),
    ('MA-11', 'Laâyoune-Sakia El Hamra'),
    ('MA-12', 'Dakhla-Oued Ed-Dahab')
ON CONFLICT (code) DO NOTHING;

-- Where our data will come from
INSERT INTO data_sources (name, base_url, description) VALUES
    ('open-meteo',              'https://open-meteo.com',
     'Free weather API — daily historical and forecast data'),
    ('ministere-equipement-eau','https://www.equipement.gov.ma',
     'Ministry of Equipment and Water — dam fill rates'),
    ('onee',                    'http://www.one.org.ma',
     'National Office of Electricity and Water — energy statistics'),
    ('iea',                     'https://www.iea.org',
     'International Energy Agency — annual country indicators')
ON CONFLICT (name) DO NOTHING;

-- The energy metrics we track from day one
INSERT INTO energy_metrics (code, description, unit) VALUES
    ('demand_gwh',  'Electricity consumption',            'GWh'),
    ('peak_mw',     'Peak power demand',                  'MW'),
    ('solar_gwh',   'Solar generation',                   'GWh'),
    ('wind_gwh',    'Wind generation',                    'GWh'),
    ('hydro_gwh',   'Hydroelectric generation',           'GWh'),
    ('thermal_gwh', 'Thermal (coal/gas/fuel) generation', 'GWh')
ON CONFLICT (code) DO NOTHING;

-- Major cities (weather anchor points), one per key region
INSERT INTO locations (region_id, name, kind, latitude, longitude) VALUES
    ((SELECT id FROM regions WHERE code = 'MA-06'), 'Casablanca', 'city', 33.57311, -7.58984),
    ((SELECT id FROM regions WHERE code = 'MA-04'), 'Rabat',      'city', 34.02088, -6.84165),
    ((SELECT id FROM regions WHERE code = 'MA-07'), 'Marrakech',  'city', 31.62947, -7.98108),
    ((SELECT id FROM regions WHERE code = 'MA-03'), 'Fès',        'city', 34.03313, -5.00028),
    ((SELECT id FROM regions WHERE code = 'MA-01'), 'Tanger',     'city', 35.75950, -5.83395),
    ((SELECT id FROM regions WHERE code = 'MA-09'), 'Agadir',     'city', 30.42780, -9.59815),
    ((SELECT id FROM regions WHERE code = 'MA-03'), 'Ifrane',     'city', 33.52280, -5.11060)
ON CONFLICT (name, kind) DO NOTHING;

-- Three of Morocco's most important dams to start with
-- (capacities in million cubic meters, approximate public figures)
INSERT INTO locations (region_id, name, kind, latitude, longitude) VALUES
    ((SELECT id FROM regions WHERE code = 'MA-06'), 'Al Massira',           'dam_site', 32.47000, -7.65000),
    ((SELECT id FROM regions WHERE code = 'MA-05'), 'Bin El Ouidane',       'dam_site', 32.11000, -6.45000),
    ((SELECT id FROM regions WHERE code = 'MA-01'), 'Oued El Makhazine',    'dam_site', 34.98000, -5.72000)
ON CONFLICT (name, kind) DO NOTHING;

INSERT INTO dams (location_id, name, basin, capacity_mcm, commissioned_year) VALUES
    ((SELECT id FROM locations WHERE name = 'Al Massira'        AND kind = 'dam_site'),
     'Al Massira',        'Oum Er-Rbia', 2657.00, 1979),
    ((SELECT id FROM locations WHERE name = 'Bin El Ouidane'    AND kind = 'dam_site'),
     'Bin El Ouidane',    'Oum Er-Rbia', 1215.00, 1953),
    ((SELECT id FROM locations WHERE name = 'Oued El Makhazine' AND kind = 'dam_site'),
     'Oued El Makhazine', 'Loukkos',      672.00, 1979)
ON CONFLICT (name) DO NOTHING;

COMMIT;
