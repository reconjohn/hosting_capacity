
# census_api_key("YOUR_KEY", install = TRUE)
options(tigris_use_cache = TRUE)

year <- 2024
state <- "CA"

# -----------------------------
# 1. Homeownership (B25003)
# -----------------------------
homeown <- get_acs(
  geography = "tract",
  state = state,
  year = year,
  variables = c(
    total = "B25003_001", #  Total occupied housing units
    owner = "B25003_002"
    # renter = "B25003_003"
  ),
  geometry = FALSE
) %>%
  select(GEOID, variable, estimate) %>%
  pivot_wider(names_from = variable, values_from = estimate) %>%
  mutate(homeownership_rate = owner / total)

# -----------------------------
# 2. Housing Type (B25024)
# -----------------------------
housing_type <- get_acs(
  geography = "tract",
  state = state,
  year = year,
  variables = c(
    total = "B25024_001", # Total housing units 
    sf_detached = "B25024_002",
    sf_attached = "B25024_003"
    # mf_2 = "B25024_004",
    # mf_3_4 = "B25024_005",
    # mf_5_9 = "B25024_006",
    # mf_10plus = "B25024_007"
  ),
  geometry = FALSE
) %>%
  select(GEOID, variable, estimate) %>%
  pivot_wider(names_from = variable, values_from = estimate) %>%
  mutate(
    # multifamily = mf_2 + mf_3_4 + mf_5_9 + mf_10plus,
    single_family_prop = (sf_detached + sf_attached) / total
    # multifamily_prop = multifamily / total
  )

# -----------------------------
# 3. Education (B15003)
# -----------------------------
edu_vars <- paste0("B15003_", str_pad(1:25, 3, pad = "0"))

education <- get_acs(
  geography = "tract",
  state = state,
  year = year,
  variables = edu_vars,
  geometry = FALSE
) %>%
  mutate(level = case_when(
    variable %in% paste0("B15003_", str_pad(1:16, 3, pad = "0")) ~ "lt_hs",
    variable %in% paste0("B15003_", str_pad(17:18, 3, pad = "0")) ~ "hs",
    variable %in% paste0("B15003_", str_pad(19:21, 3, pad = "0")) ~ "some_college",
    variable %in% paste0("B15003_", str_pad(22:25, 3, pad = "0")) ~ "ba_plus"
  )) %>%
  group_by(GEOID, level) %>%
  summarise(estimate = sum(estimate)) %>%
  ungroup() %>%     
  pivot_wider(names_from = level, values_from = estimate) %>%
  mutate(
    # lt_hs_prop = lt_hs / total,
    # hs_prop = hs / total,
    # some_college_prop = some_college / total,
    ba_plus_prop = ba_plus / (lt_hs + hs + some_college + ba_plus)
  )

# -----------------------------
# 4. Income (B19013)
# -----------------------------
income <- get_acs(
  geography = "tract",
  state = state,
  year = year,
  variables = "B19013_001",
  geometry = FALSE
) %>%
  rename(median_income = estimate) %>%
  select(GEOID, median_income)

# -----------------------------
# 5. Housing Vintage (B25034)
# -----------------------------
vintage_vars <- paste0("B25034_", str_pad(1:10, 3, pad = "0"))

vintage <- get_acs(
  geography = "tract",
  state = state,
  year = year,
  variables = vintage_vars,
  geometry = FALSE
) %>%
  select(GEOID, variable, estimate) %>%
  pivot_wider(names_from = variable, values_from = estimate) %>%
  mutate(
    total = rowSums(across(starts_with("B25034_"))), # Total housing units 
    # proportion built 2010 or later
    built_2010plus_prop = B25034_002 / total
    # across(starts_with("B25034_"), ~ .x / total, .names = "{.col}_prop")
  )

# -----------------------------
# 6. Race (B03002)
# -----------------------------
race <- get_acs(
  geography = "tract",
  state = state,
  year = year,
  variables = c(
    total = "B03002_001",  # Total population
    white = "B03002_003",
    black = "B03002_004",
    asian = "B03002_006",
    hispanic = "B03002_012"
  ),
  geometry = FALSE
) %>%
  select(GEOID, variable, estimate) %>%
  pivot_wider(names_from = variable, values_from = estimate) %>%
  mutate(
    white_prop = white / total
    # black_prop = black / total,
    # asian_prop = asian / total,
    # hispanic_prop = hispanic / total
  )

# -----------------------------
# 7. Combine all datasets
# -----------------------------
full <- homeown %>%
  left_join(housing_type, by = "GEOID") %>%
  left_join(education, by = "GEOID") %>%
  left_join(income, by = "GEOID") %>%
  left_join(vintage, by = "GEOID") %>%
  left_join(race, by = "GEOID")


data <- full %>% 
  dplyr::select(GEOID, total.y, homeownership_rate, single_family_prop,
                ba_plus_prop, median_income, built_2010plus_prop,white_prop)

save(data, file = "./data/acs.RData")
load("./data/acs.RData")
