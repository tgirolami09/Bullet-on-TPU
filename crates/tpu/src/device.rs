use std::{path::PathBuf, sync::Arc};

use crate::{
    hlo::Precision,
    pjrt::{Api, Client},
};

pub type Result<T> = std::result::Result<T, String>;

/// A set of accelerator chips driven through a PJRT plugin, used data-parallel.
pub struct TpuDevice {
    client: Arc<Client>,
    replicas: usize,
    precision: Precision,
}

impl TpuDevice {
    /// Open the PJRT plugin and use every addressable device.
    ///
    /// The plugin is found from `BULLET_PJRT_PLUGIN`, then `TPU_LIBRARY_PATH`, then the `libtpu`
    /// Python package (as installed on Cloud TPU / Kaggle TPU VMs).
    pub fn new() -> Result<Arc<Self>> {
        Self::with_plugin(find_plugin()?, None, Precision::High)
    }

    /// Open the plugin at `path`, using `replicas` devices (all if `None`).
    pub fn with_plugin(path: impl Into<PathBuf>, replicas: Option<usize>, precision: Precision) -> Result<Arc<Self>> {
        let path = path.into();
        let api = Api::load(&path)?;
        let client = Client::new(api)?;
        let available = client.devices().len();
        let replicas = replicas.unwrap_or(available);

        if replicas == 0 || replicas > available {
            return Err(format!("Requested {replicas} devices but {available} are available"));
        }

        Ok(Arc::new(Self { client, replicas, precision }))
    }

    pub fn client(&self) -> &Arc<Client> {
        &self.client
    }

    /// Number of devices used (each processes `batch_size / replicas` positions per step).
    pub fn replicas(&self) -> usize {
        self.replicas
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Use single-pass bf16 matrix multiplication everywhere (faster, less accurate).
    pub fn set_precision(self: &mut Arc<Self>, precision: Precision) {
        Arc::get_mut(self).expect("Device is shared, set the precision before using it").precision = precision;
    }

    pub fn name(&self) -> String {
        let platform = self.client.platform_name().unwrap_or_else(|_| "unknown".into());
        let kind = self.client.devices().first().and_then(|d| self.client.device_kind(*d).ok()).unwrap_or_default();
        let platform = format!("{platform} {kind}");
        let (major, minor) = self.client.api().version();
        format!("{platform} x{} (PJRT {major}.{minor}, {:?} precision)", self.replicas, self.precision)
    }
}

fn find_plugin() -> Result<PathBuf> {
    for var in ["BULLET_PJRT_PLUGIN", "TPU_LIBRARY_PATH"] {
        if let Ok(path) = std::env::var(var) {
            return Ok(path.into());
        }
    }

    let out = std::process::Command::new("python3")
        .args(["-c", "import libtpu, os; print(os.path.join(os.path.dirname(libtpu.__file__), 'libtpu.so'))"])
        .output()
        .map_err(|e| format!("Could not locate libtpu: {e}"))?;
    let path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());

    if out.status.success() && path.exists() {
        Ok(path)
    } else {
        Err("Could not locate a PJRT plugin: set BULLET_PJRT_PLUGIN or install libtpu".into())
    }
}
