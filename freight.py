from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMRegressor

SEED = 17
CITIES = ('pickup', 'delivery')
GEO = [f'{side}_{axis}' for side in CITIES for axis in ('lat', 'lon')]
OPTIONAL = [*GEO, 'market_index', 'quote_signal']
CAT = ['pickup', 'delivery', 'equipment', 'lane', 'weekday']
MODELS = ['Equipment median', 'Ridge', 'Robust additive', 'Robust additive + trend', 'Calendar + geography', 'Recent-level additive', 'Boosted trees', 'Blended RPM']
PROBE = 'Quote ablation'


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    
    f = raw.copy()
    required = {'pickup', 'delivery', 'distance', 'equipment', 'weight', 'date'}
    if required - set(f):
        raise ValueError(f'Missing required columns: {sorted(required - set(f))}')
    if 'load_id' in f and (f.load_id.isna().any() or f.load_id.duplicated().any()):
        raise ValueError('Missing or duplicate load_id')
    
    for col in (*CITIES, 'equipment'):
        f[col] = f[col].astype('string').str.strip().replace('', pd.NA).fillna('__unknown__')
    f['date'] = pd.to_datetime(f.date, format='%Y-%m-%d', errors='raise')
    if f.date.isna().any():
        raise ValueError('Missing shipment date')
    for col in ['distance', 'weight', *OPTIONAL, *(['posted_rate'] if 'posted_rate' in f else [])]:
        f[col] = pd.to_numeric(f[col], errors='coerce').replace([np.inf, -np.inf], np.nan) if col in f else np.nan
    for col in ['distance', *(['posted_rate'] if 'posted_rate' in f else [])]:
        if (f[col].isna() | f[col].le(0)).any():
            raise ValueError(f'{col} must be finite and positive')
    
    f['weight_bad'] = (f.weight.isna() | f.weight.le(0)).astype(float)
    f.loc[f.weight <= 0, 'weight'] = np.nan  # No evidence that a sign flip restores ground truth.
    f.loc[f.market_index <= 0, 'market_index'] = np.nan
    return f.reset_index(drop=True)


class Design:
    
    def fit(self, f: pd.DataFrame) -> Design:
        
        self.start = f.date.min()
        self.weight = f.groupby('equipment').weight.median()
        self.w0 = f.weight.median()
        geo_parts = [f[[s, f'{s}_lat', f'{s}_lon']].set_axis(['city', 'lat', 'lon'], axis=1) for s in CITIES]
        self.geo = pd.concat(geo_parts).groupby('city')[['lat', 'lon']].median()
        self.g0 = self.geo.median()
        recent = f[f.date > f.date.max() - pd.Timedelta(days=28)]
        self.market = recent.groupby(recent.date.dt.dayofweek).market_index.median()
        self.m0 = f.market_index.median()
        self.q0 = f.quote_signal.median()
        _, cats = self.blocks(f.reset_index(drop=True))
        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=float).fit(cats)
        
        return self

    def blocks(self, f):
        
        dt = f.date.dt
        dow = dt.dayofweek
        d = f.distance.to_numpy()
        w = f.weight.fillna(f.equipment.map(self.weight)).fillna(self.w0).to_numpy()
        m = f.market_index.fillna(dow.map(self.market)).fillna(self.m0).to_numpy()
        g = {f'{s}_{a}': f[f'{s}_{a}'].fillna(f[s].map(self.geo[a])).fillna(self.g0[a]).to_numpy() for s in CITIES for a in ['lat', 'lon']}
        ld = np.log(d / 600)
        x = {'log_miles': ld, 'weight_10k': (w-32000)/10000, 'weight_missing': f.weight_bad,
             'market': m-1, 'month_end': ((dt.days_in_month-dt.day) < 3).astype(float),
             'sin_month': np.sin(2*np.pi*(dt.day-1)/dt.days_in_month),
             'cos_month': np.cos(2*np.pi*(dt.day-1)/dt.days_in_month)}
        
        for k in (120, 200, 350, 550, 900, 1500, 2300):
            x[f'miles_gt_{k}'] = np.maximum(ld - np.log(k/600), 0)
        for k in (16000, 28000, 38000, 43000):
            x[f'weight_gt_{k}'] = np.maximum(w-k, 0)/10000
        for s in CITIES:
            x[f'{s}_lat'] = (g[f'{s}_lat']-36)/8
            x[f'{s}_lon'] = (g[f'{s}_lon']+90)/15
        
        dx = (g['delivery_lon']-g['pickup_lon'])*np.cos(np.deg2rad((g['delivery_lat']+g['pickup_lat'])/2))
        dy = g['delivery_lat']-g['pickup_lat']
        length = np.maximum(np.hypot(dx,dy),1e-5)
        x['eastward'] = dx/length
        x['northward'] = dy/length
        x['trend'] = (f.date-self.start).dt.days.to_numpy()/100
        x['quote'] = f.quote_signal.fillna(self.q0).to_numpy()-2
        cats = pd.DataFrame({'pickup': f.pickup, 'delivery': f.delivery, 'equipment': f.equipment,
                             'lane': f.pickup+' > '+f.delivery, 'weekday': dow.astype(str)})
        
        for side, key in [('pickup', 'origin_zone'), ('delivery', 'dest_zone')]:
            lon_bin = np.floor(g[f'{side}_lon'] / 10).astype(int)
            lat_bin = np.floor(g[f'{side}_lat'] / 5).astype(int)
            cats[key] = pd.Series(lon_bin).astype(str) + ':' + pd.Series(lat_bin).astype(str)
        cats['zone_lane'] = cats.origin_zone+' > '+cats.dest_zone
        cats['equipment_origin'] = cats.equipment+'@'+cats.origin_zone
        cats['equipment_dest'] = cats.equipment+'@'+cats.dest_zone
        qend = dt.month.isin([3, 6, 9, 12]).astype(float)
        rem = dt.days_in_month-dt.day
        x['q_month'] = qend
        x['q_ramp'] = qend*np.maximum(0, 30-rem)/30
        x['q_lastweek'] = qend*np.maximum(0, 7-rem)/7
        
        for eq in ['Reefer', 'Flatbed']:
            mask = f.equipment.eq(eq).astype(float)
            x[eq+'_miles'] = mask*ld
            x[eq+'_weight'] = mask*(w-32000)/10000
            x[eq+'_market'] = mask*(m-1)
        
        return pd.DataFrame(x), cats

    def matrix(self, f, trend=False, quote=False, extended=False):
        
        x, c = self.blocks(f.reset_index(drop=True))
        if not trend:
            x = x.drop(columns='trend')
        if not quote:
            x = x.drop(columns='quote')
        encoded = self.ohe.transform(c)
        
        if not extended:
            x = x.loc[:, ~x.columns.str.startswith(('q_', 'Reefer_', 'Flatbed_'))]
            encoded = encoded[:, :sum(map(len, self.ohe.categories_[:len(CAT)]))]
        return sparse.hstack([sparse.csr_matrix(x.to_numpy(dtype=float)), encoded], format='csr')


class RateModel:
    
    def __init__(self, name: str):
        if name not in [*MODELS, PROBE]:
            raise ValueError(name)
        self.name = name

    def _matrix(self, f: pd.DataFrame):
        return self.design.matrix(
            f,
            trend=self.name in ('Robust additive + trend', 'Boosted trees'),
            quote=self.name == PROBE,
            extended=self.name in ('Calendar + geography', 'Recent-level additive', 'Boosted trees', PROBE),
        )

    def fit(self, f: pd.DataFrame) -> RateModel:
        
        y = (f.posted_rate/f.distance).to_numpy()
        if self.name == 'Equipment median':
            self.mid = float(np.median(y))
            self.by = pd.Series(y, index=f.index).groupby(f.equipment).median()
            return self
        if self.name == 'Blended RPM':
            self.parts = [RateModel(n).fit(f) for n in ('Recent-level additive','Boosted trees')]
            return self
        self.design = Design().fit(f)
        X = self._matrix(f)
        
        if self.name == 'Boosted trees':
            self.model = LGBMRegressor(objective='huber', alpha=.9, n_estimators=380, learning_rate=.055,
                    num_leaves=31, min_child_samples=40, colsample_bytree=.85, reg_lambda=2,
                    random_state=SEED, n_jobs=2, deterministic=True, force_col_wise=True, verbosity=-1)
            self.model.fit(X, y)
        else:
            # Ridge with Huber iteratively reweighted least squares; extremes remain in all evaluations.
            weights = np.ones(len(y))
            self.model = Ridge(alpha=2, solver='lsqr', tol=2e-6)
            for _ in range(1 if self.name == 'Ridge' else 6):
                self.model.fit(X, y, sample_weight=weights)
                r = y - self.model.predict(X)
                scale = max(1e-4, 1.4826*np.median(np.abs(r-np.median(r))))
                weights = np.minimum(1, 1.35*scale/np.maximum(np.abs(r),1e-9))
        
        self.offset = 0.0
        if self.name == 'Recent-level additive':
            last_month = f.date > f.date.max() - pd.Timedelta(days=28)
            self.offset = float(np.median((y-self.model.predict(X))[last_month]))
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        
        if self.name == 'Blended RPM':
            return .75*self.parts[0].predict(f) + .25*self.parts[1].predict(f)
        if self.name == 'Equipment median':
            rpm = f.equipment.map(self.by).fillna(self.mid).to_numpy()
        else:
            X = self._matrix(f)
            if self.name == 'Boosted trees':
                rpm = self.model.booster_.predict(X,num_threads=2)
            else:
                rpm = self.model.predict(X) + self.offset
        return np.maximum(.01, rpm*f.distance.to_numpy())
