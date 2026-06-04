import torch
import torch.nn as nn
import torch.nn.functional as F

class ODESolver(nn.Module):
    """Simple Euler ODE Solver for PKPD dynamics"""
    def __init__(self, func, steps=5):
        super().__init__()
        self.func = func # Derivative function: f(h, t, cond)
        self.steps = steps

    def forward(self, h0, dt, cond):
        h = h0
        # Divide interval into smaller steps
        step_size = dt / self.steps
        
        for _ in range(self.steps):
            # To prevent graph from accumulating over many steps in solve loop
            # we must ensure each step is its own differentiable node
            dh = self.func(h, cond)
            h = h + dh * step_size
            
        return h

class PKInformedODEFunc(nn.Module):
    """
    Flexible Knowledge-Guided ODE.
    dh/dt = Physics(h) + Neural_Correction(h)
    Allows the model to maintain physical sense while capturing complex data.
    """
    def __init__(self, hidden, cond_dim):
        super().__init__()
        # 1. Physics Branch: Predicts ke
        self.ke_net = nn.Sequential(
            nn.Linear(hidden + cond_dim, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
            nn.Softplus()
        )
        
        # 2. Neural Correction Branch: Captures non-linearities the formula misses
        self.correction_net = nn.Sequential(
            nn.Linear(hidden + cond_dim, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, hidden),
            nn.Tanh()
        )
        
        # 3. Balancing factor (learned)
        self.lambda_physics = nn.Parameter(torch.tensor([0.5]))

    def forward(self, h, cond):
        # Predict ke for the physics part
        inputs = torch.cat([h, cond], dim=-1)
        ke = self.ke_net(inputs)
        
        # Physics derivative: -ke * h
        dhdt_physics = -ke * h
        
        # Neural correction: can be anything
        dhdt_neural = self.correction_net(inputs)
        
        # Combined derivative: Weighted sum
        # This allows the model to ignore physics if it's hurting performance
        return self.lambda_physics * dhdt_physics + (1.0 - self.lambda_physics) * dhdt_neural


class GraphConditionedLatentDynamics(nn.Module):
    """
    Graph-conditioned latent ODE block for PK prediction.

    The molecular/context conditioning acts in two places:
      1. It perturbs the initial latent state.
      2. It modulates and augments the vector field during Euler integration.
    """

    def __init__(
        self,
        hidden: int,
        cond_dim: int,
        dropout: float,
        dynamics_mode: str = "hybrid",
        physics_lambda_init: float = 0.5,
        use_film: bool = True,
    ):
        super().__init__()
        self.hidden = hidden
        self.cond_dim = cond_dim
        self.dynamics_mode = dynamics_mode
        self.use_film = use_film and cond_dim > 0

        ode_in = hidden + cond_dim + 1
        self.ke_net = nn.Sequential(
            nn.Linear(ode_in, max(8, hidden // 2)),
            nn.Tanh(),
            nn.Linear(max(8, hidden // 2), 1),
            nn.Softplus(),
        )
        self.correction_net = nn.Sequential(
            nn.Linear(ode_in, max(8, hidden // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(8, hidden // 2), hidden),
            nn.Tanh(),
        )
        self.generic_vf = nn.Sequential(
            nn.Linear(ode_in, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.lambda_physics = nn.Parameter(torch.tensor(float(physics_lambda_init)))

        if cond_dim > 0:
            self.init_residual = nn.Sequential(
                nn.LayerNorm(hidden + cond_dim + 1),
                nn.Linear(hidden + cond_dim + 1, hidden),
                nn.Tanh(),
            )
            self.field_residual = nn.Sequential(
                nn.LayerNorm(cond_dim + 1),
                nn.Linear(cond_dim + 1, hidden),
                nn.Tanh(),
            )
            self.field_gate = nn.Sequential(
                nn.LayerNorm(cond_dim + 1),
                nn.Linear(cond_dim + 1, hidden),
                nn.Sigmoid(),
            )
            if self.use_film:
                self.init_film = nn.Linear(cond_dim + 1, hidden * 2)
                self.field_film = nn.Linear(cond_dim + 1, hidden * 2)
            else:
                self.init_film = None
                self.field_film = None
        else:
            self.init_residual = None
            self.field_residual = None
            self.field_gate = None
            self.init_film = None
            self.field_film = None

    def initialize_state(
        self,
        h0: torch.Tensor,
        cond: torch.Tensor,
        has_mol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cond_dim == 0:
            return h0
        if has_mol is None:
            has_mol = h0.new_ones(h0.size(0), 1)
        fused = torch.cat([h0, cond, has_mol], dim=1)
        h = h0 + self.init_residual(fused)
        if self.init_film is not None:
            gamma, beta = self.init_film(torch.cat([cond, has_mol], dim=1)).chunk(2, dim=1)
            h = h * (1.0 + torch.tanh(gamma)) + beta
        return h

    def derivative(self, h: torch.Tensor, cond: torch.Tensor, t_i: torch.Tensor) -> torch.Tensor:
        if self.cond_dim > 0:
            cond_time = torch.cat([cond, t_i], dim=1)
            state = h
            if self.field_film is not None:
                gamma, beta = self.field_film(cond_time).chunk(2, dim=1)
                state = state * (1.0 + torch.tanh(gamma)) + beta
            ode_in = torch.cat([state, cond, t_i], dim=1)
        else:
            cond_time = None
            ode_in = torch.cat([h, t_i], dim=1)

        if self.dynamics_mode == "generic":
            dh = self.generic_vf(ode_in)
        else:
            ke = self.ke_net(ode_in)
            lam = torch.clamp(self.lambda_physics, 0.0, 1.0)
            dh = lam * (-ke * h) + (1.0 - lam) * self.correction_net(ode_in)

        if self.cond_dim > 0:
            dh = dh + self.field_gate(cond_time) * self.field_residual(cond_time)
        return dh

    def evolve(self, h: torch.Tensor, cond: torch.Tensor, tau: torch.Tensor, steps: int) -> torch.Tensor:
        if self.dynamics_mode == "none":
            return h
        tau = tau.clamp_min(0.0).view(-1, 1)
        n_steps = max(1, steps)
        dt = tau / n_steps
        for i in range(n_steps):
            t_i = tau * (float(i) / n_steps)
            h = h + dt * self.derivative(h, cond, t_i)
        return h


class ConcentrationODE(nn.Module):
    """
    Physics-informed single-compartment PK ODE in concentration space.

    dC/dt = -ke(mol_emb) * C + (1-λ) * neural_correction(C, t, mol_emb)
    C(0)  = dose_proj(dose_std) / Vd(mol_emb)

    ke and Vd are predicted from the molecular embedding so the elimination
    rate constant is genuinely drug-specific — something a tabular encoder
    encoding pre-aggregated dose-history windows cannot express.

    Unlike the latent-space ODE, the physics prior here is physically
    meaningful: first-order elimination is the standard 1-compartment PK model.
    """

    def __init__(
        self,
        mol_dim: int,
        hidden: int,
        steps: int = 20,
        physics_lambda_init: float = 0.8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.steps = steps

        # Maps standardized log-dose feature → positive initial concentration scale
        self.dose_proj = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Softplus(),
        )

        # Drug-specific PK parameters from molecular structure
        self.ke_net = nn.Sequential(
            nn.Linear(mol_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
            nn.Softplus(),  # ke > 0: elimination rate constant
        )
        self.log_Vd_net = nn.Sequential(
            nn.Linear(mol_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),  # log volume of distribution (unconstrained)
        )

        # Neural correction: captures non-first-order behavior
        # Input: mol_emb + relative_concentration + relative_time
        self.correction_net = nn.Sequential(
            nn.Linear(mol_dim + 2, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
            nn.Tanh(),  # bounded, so correction can't dominate
        )

        # λ=1 → pure physics, λ=0 → pure neural correction
        self.lambda_physics = nn.Parameter(torch.tensor(float(physics_lambda_init)))

    def forward(
        self,
        mol_emb: torch.Tensor,   # (B, mol_dim)
        dose_std: torch.Tensor,  # (B,) standardised log-dose feature
        tau_dose: torch.Tensor,  # (B,) normalised time since last dose
    ) -> tuple[torch.Tensor, dict]:
        # Drug-specific PK parameters
        ke = self.ke_net(mol_emb).squeeze(-1)          # (B,) elimination rate
        log_Vd = self.log_Vd_net(mol_emb).squeeze(-1)  # (B,)
        Vd = torch.exp(log_Vd).clamp(min=1e-3, max=1e3)

        # Initial concentration: C(0) = dose / Vd
        C0 = self.dose_proj(dose_std.unsqueeze(-1)).squeeze(-1) / Vd  # (B,)

        # Euler integration from 0 to tau_dose
        C = C0.clone()
        tau = tau_dose.clamp(min=0.0)   # (B,)
        n_steps = max(1, self.steps)
        dt = tau / n_steps              # (B,) step size
        lam = torch.clamp(self.lambda_physics, 0.0, 1.0)

        for step in range(n_steps):
            t_rel = torch.full_like(tau, step / n_steps)          # position in [0,1]
            C_rel = C / C0.abs().clamp(min=1e-8)                  # relative conc

            dC_physics = -ke * C                                   # 1st-order elimination
            corr_in = torch.cat(
                [mol_emb, C_rel.unsqueeze(-1), t_rel.unsqueeze(-1)], dim=-1
            )
            dC_corr = self.correction_net(corr_in).squeeze(-1) * C0  # scale correction

            dC = lam * dC_physics + (1.0 - lam) * dC_corr
            C = C + dC * dt

        return C, {
            "ke": ke.detach(),
            "log_Vd": log_Vd.detach(),
            "lambda_physics": float(lam.item()),
        }
