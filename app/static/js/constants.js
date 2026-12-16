export const BANDS = {
  critical: { name: 'Critical', range: 'Riskiest 10% of scored listings', tone: 'critical' },
  high: { name: 'High', range: '80th–90th percentile of risk', tone: 'high' },
  watch: { name: 'Watch', range: '50th–80th percentile of risk', tone: 'watch' },
  lower: { name: 'Lower', range: 'Safest half of scored listings', tone: 'lower' },
};
export const BAND_ORDER = ['critical', 'high', 'watch', 'lower'];

export const GROUPS = [
  { key: 'listing', label: 'Listing facts' },
  { key: 'rescuer', label: 'Rescuer load' },
  { key: 'description', label: 'Description' },
  { key: 'photo', label: 'Photo' },
];

export const GENDERS = { 1: 'Male', 2: 'Female', 3: 'Not given' };
export const SIZES = { 1: 'Small', 2: 'Medium', 3: 'Large', 4: 'Extra large' };
export const FUR = { 1: 'Short', 2: 'Medium', 3: 'Long' };
export const YES_NO = { 1: 'Yes', 2: 'No', 3: 'Not stated' };
export const HEALTH = { 1: 'Healthy', 2: 'Minor injury', 3: 'Severe injury', 4: 'Other condition' };
export const AVAILABILITY = {
  available: 'Available',
  reserved: 'Reserved',
  medical_hold: 'Medical hold',
};
export const RESERVED_HOLD = new Set(['reserved', 'medical_hold']);
export const CADENCE_LABEL = { one_time: 'One-time', monthly: 'Monthly' };

export function ageLabel(months) {
  const m = Number(months);
  if (!Number.isFinite(m)) return '';
  if (m < 12) return `${m} mo`;
  const years = Math.floor(m / 12);
  const rest = m % 12;
  return rest ? `${years} yr ${rest} mo` : `${years} yr`;
}
