#include "mj_kdl_wrapper/mj_kdl_wrapper.hpp"
#ifdef MJ_KDL_PYTHON_RENDER
#include "mj_kdl_wrapper/render.hpp"
#endif
#ifdef MJ_KDL_PYTHON_VIEWER
#include "mj_kdl_wrapper/viewer.hpp"
#endif

#include <mujoco/mujoco.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using mj_kdl::AttachKind;
using mj_kdl::AttachTarget;
using mj_kdl::CameraSpec;
using mj_kdl::Condim;
using mj_kdl::CtrlMode;
using mj_kdl::ElementKind;
using mj_kdl::ElementRef;
using mj_kdl::RobotSpec;
using mj_kdl::SceneObject;
using mj_kdl::SceneSpec;
using mj_kdl::Shape;

struct PyAttachTarget
{
    AttachKind  kind = AttachKind::World;
    std::string name;
};

struct PyAttachmentSpec
{
    std::string                                      mjcf_path;
    PyAttachTarget                                   attach_to;
    std::string                                      prefix;
    std::array<double, 3>                            pos  = { 0.0, 0.0, 0.0 };
    std::array<double, 4>                            quat = { 0.0, 0.0, 0.0, 1.0 };
    std::vector<mj_kdl::CtrlModeSpec>                modes;
    std::vector<std::pair<std::string, std::string>> contact_exclusions;
};

struct PyRobotSpec
{
    std::string                       path;
    std::string                       prefix;
    PyAttachTarget                    attach_to;
    std::array<double, 3>             pos  = { 0.0, 0.0, 0.0 };
    std::array<double, 4>             quat = { 0.0, 0.0, 0.0, 1.0 };
    std::vector<PyAttachmentSpec>     attachments;
    std::vector<mj_kdl::CtrlModeSpec> modes = mj_kdl::RobotSpec{}.modes;
};

struct PyModelInstance
{
    std::string                                    id;
    std::string                                    mjcf_path;
    std::optional<ElementRef>                      parent;
    std::array<double, 3>                          pos  = { 0.0, 0.0, 0.0 };
    std::array<double, 4>                          quat = { 0.0, 0.0, 0.0, 1.0 };
    std::vector<mj_kdl::CtrlModeSpec>              modes;
    bool                                           free = false;
    std::vector<std::pair<ElementRef, ElementRef>> contact_exclusions;
};

struct PySceneObject
{
    std::string                          name;
    std::string                          mjcf_path;
    std::string                          prefix;
    PyAttachTarget                       attach_to;
    Shape                                shape = Shape::Unspecified;
    std::string                          mesh_path;
    std::optional<std::array<double, 3>> size;
    std::array<double, 3>                pos  = { 0.0, 0.0, 0.0 };
    std::array<double, 4>                quat = { 0.0, 0.0, 0.0, 1.0 };
    std::optional<std::array<float, 4>>  rgba;
    bool                                 fixed = false;
    std::optional<double>                mass;
    Condim                               condim = Condim::Tangential;
    std::optional<std::array<double, 3>> friction;
    int                                  contype     = SceneObject{}.contype;
    int                                  conaffinity = SceneObject{}.conaffinity;
    int                                  group       = SceneObject{}.group;
};

struct PyCameraSpec
{
    std::string                          name;
    std::string                          instance;
    std::string                          body;
    std::optional<std::array<double, 3>> pos;
    std::array<double, 4>                quat = { 0.0, 0.0, 0.0, 1.0 };
    std::optional<double>                fovy;
};

struct PySiteSpec
{
    std::string           instance;
    std::string           body;
    std::string           name;
    std::array<double, 3> pos   = { 0.0, 0.0, 0.0 };
    std::array<double, 4> quat  = { 0.0, 0.0, 0.0, 1.0 };
    double                size  = mj_kdl::SiteSpec{}.size;
    int                   group = mj_kdl::SiteSpec{}.group;
};

struct PySceneSpec
{
    std::vector<PyRobotSpec>             robots;
    std::optional<double>                timestep;
    std::optional<std::array<double, 3>> gravity;
    std::optional<bool>                  use_stage;
    std::string                          stage;
    double                               floor_z              = 0.0;
    bool                                 speculative_contacts = false;
    mj_kdl::Integrator                   integrator           = mj_kdl::Integrator::Robot;
    mj_kdl::Solver                       solver               = mj_kdl::Solver::Robot;
    std::vector<PySceneObject>           objects;
    std::vector<PySiteSpec>              sites;
    std::vector<PyCameraSpec>            cameras;
    std::vector<PyModelInstance>         instances;
};

struct PyForceTorqueSensorSpec
{
    std::string name;
    std::string force_sensor;
    std::string torque_sensor;
    std::string frame_site;
};

struct PyToolFrameSpec
{
    std::string                          tool_body;
    std::string                          tcp_site;
    std::vector<PyForceTorqueSensorSpec> ft_sensors;
};

struct PyToolFrameRef
{
    std::optional<ElementRef>                 tool_body;
    std::optional<ElementRef>                 tcp_site;
    std::vector<mj_kdl::ForceTorqueSensorRef> ft_sensors;
};

struct PyEnv;
struct PyRobot;

AttachTarget to_cpp(const PyAttachTarget &src)
{
    AttachTarget out;
    out.kind = src.kind;
    if (src.kind != AttachKind::World) out.name = src.name;
    return out;
}

mj_kdl::AttachmentSpec to_cpp(const PyAttachmentSpec &src)
{
    mj_kdl::AttachmentSpec out;
    out.mjcf_path = src.mjcf_path;
    out.attach_to = to_cpp(src.attach_to);
    out.prefix    = src.prefix;
    std::ranges::copy(src.pos, out.pos);
    std::ranges::copy(src.quat, out.quat);
    out.modes              = src.modes;
    out.contact_exclusions = src.contact_exclusions;
    return out;
}

RobotSpec to_cpp(const PyRobotSpec &src)
{
    RobotSpec out;
    out.path      = src.path;
    out.prefix    = src.prefix;
    out.attach_to = to_cpp(src.attach_to);
    std::ranges::copy(src.pos, out.pos);
    std::ranges::copy(src.quat, out.quat);
    out.attachments.reserve(src.attachments.size());
    for (const auto &item : src.attachments) out.attachments.push_back(to_cpp(item));
    out.modes = src.modes;
    return out;
}

SceneObject to_cpp(const PySceneObject &src)
{
    SceneObject out;
    out.name      = src.name;
    out.mjcf_path = src.mjcf_path;
    out.prefix    = src.prefix;
    out.attach_to = to_cpp(src.attach_to);
    out.shape     = src.shape;
    out.mesh_path = src.mesh_path;
    std::ranges::copy(src.pos, out.pos);
    std::ranges::copy(src.quat, out.quat);
    out.fixed       = src.fixed;
    out.condim      = src.condim;
    out.contype     = src.contype;
    out.conaffinity = src.conaffinity;
    out.group       = src.group;
    if (src.rgba) {
        std::ranges::copy(*src.rgba, out.rgba);
        out.has_rgba = true;
    }
    if (src.mjcf_path.empty()) {
        if (!src.size)
            throw std::runtime_error("SceneObject.size must be set for primitive objects");
        if (!src.mass && !src.fixed)
            throw std::runtime_error("SceneObject.mass must be set for non-fixed primitives");
        if (!src.friction && !src.fixed)
            throw std::runtime_error("SceneObject.friction must be set for non-fixed primitives");
        std::ranges::copy(*src.size, out.size);
        if (src.mass) out.mass = *src.mass;
        if (src.friction) std::ranges::copy(*src.friction, out.friction);
    }
    return out;
}

CameraSpec to_cpp(const PyCameraSpec &src)
{
    CameraSpec out;
    out.name     = src.name;
    out.instance = src.instance;
    out.body     = src.body;
    if (!src.pos) throw std::runtime_error("CameraSpec.pos must be set");
    if (!src.fovy) throw std::runtime_error("CameraSpec.fovy must be set");
    std::ranges::copy(*src.pos, out.pos);
    std::ranges::copy(src.quat, out.quat);
    out.fovy = *src.fovy;
    return out;
}

SceneSpec to_cpp(const PySceneSpec &src)
{
    SceneSpec out;
    if (!src.timestep) throw std::runtime_error("SceneSpec.timestep must be set");
    if (!src.gravity) throw std::runtime_error("SceneSpec.gravity must be set");
    if (!src.use_stage) throw std::runtime_error("SceneSpec.use_stage must be set");
    out.timestep             = *src.timestep;
    out.gravity              = *src.gravity;
    out.use_stage            = *src.use_stage;
    out.stage                = src.stage;
    out.floor_z              = src.floor_z;
    out.speculative_contacts = src.speculative_contacts;
    out.integrator           = src.integrator;
    out.solver               = src.solver;
    out.robots.reserve(src.robots.size());
    for (const auto &item : src.robots) out.robots.push_back(to_cpp(item));
    out.objects.reserve(src.objects.size());
    for (const auto &item : src.objects) out.objects.push_back(to_cpp(item));
    out.sites.reserve(src.sites.size());
    for (const auto &item : src.sites) {
        mj_kdl::SiteSpec site;
        site.instance = item.instance;
        site.body     = item.body;
        site.name     = item.name;
        std::ranges::copy(item.pos, site.pos);
        std::ranges::copy(item.quat, site.quat);
        site.size  = item.size;
        site.group = item.group;
        out.sites.push_back(site);
    }
    out.cameras.reserve(src.cameras.size());
    for (const auto &item : src.cameras) out.cameras.push_back(to_cpp(item));
    out.instances.reserve(src.instances.size());
    for (const auto &item : src.instances) {
        mj_kdl::ModelInstance instance;
        instance.id        = item.id;
        instance.mjcf_path = item.mjcf_path;
        instance.parent    = item.parent;
        std::ranges::copy(item.pos, instance.pos);
        std::ranges::copy(item.quat, instance.quat);
        instance.modes              = item.modes;
        instance.free               = item.free;
        instance.contact_exclusions = item.contact_exclusions;
        out.instances.push_back(std::move(instance));
    }
    return out;
}

KDL::JntArray to_jnt_array(const std::vector<double> &values, int expected)
{
    if (static_cast<int>(values.size()) != expected) {
        throw std::invalid_argument(
          "expected " + std::to_string(expected) + " joint values, got "
          + std::to_string(values.size())
        );
    }
    KDL::JntArray out(expected);
    for (int i = 0; i < expected; ++i) out(i) = values[static_cast<size_t>(i)];
    return out;
}

KDL::JntArray to_jnt_array(const py::object &values, int expected)
{
    if (py::isinstance<KDL::JntArray>(values)) {
        const auto &q = values.cast<const KDL::JntArray &>();
        if (static_cast<int>(q.rows()) != expected) {
            throw std::invalid_argument(
              "expected " + std::to_string(expected) + " joint values, got "
              + std::to_string(q.rows())
            );
        }
        return q;
    }
    return to_jnt_array(values.cast<std::vector<double>>(), expected);
}

// A copy, not a view: reset() replaces the port buffers a view would point into.
template<typename T, typename Values> py::array_t<T> read_only_array(const Values &values)
{
    py::array_t<T> out(static_cast<py::ssize_t>(values.size()));
    std::ranges::copy(values, out.mutable_data());
    py::detail::array_proxy(out.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
    return out;
}

// The KDL types are registered by PyKDL, so a cast needs it imported. Not cached in a static: the
// import may release the GIL, and a second thread would then wait on the static while holding it.
void import_pykdl() { py::module_::import("PyKDL"); }

template<typename T> py::object to_pykdl(const T &value)
{
    import_pykdl();
    try {
        return py::cast(value);
    } catch (const py::cast_error &err) {
        throw std::runtime_error(
          std::string("PyKDL did not register a compatible KDL caster: ") + err.what()
        );
    }
}

bool holder_constructed(PyObject *self)
{
    return reinterpret_cast<py::detail::instance *>(self)
      ->get_value_and_holder()
      .holder_constructed();
}

// Shows the cycle collector the Python objects T keeps: an Env's callbacks, a handle's Env.
template<typename T, py::object T::*...Refs>
int gc_traverse(PyObject *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    if (!holder_constructed(self)) return 0;
    const T &value = py::cast<T &>(py::handle(self));
    for (PyObject *kept : { (value.*Refs).ptr()... }) Py_VISIT(kept);
    return 0;
}

template<typename T, py::object T::*...Refs> int gc_clear(PyObject *self)
{
    if (!holder_constructed(self)) return 0;
    T &value = py::cast<T &>(py::handle(self));
    ((value.*Refs = py::object()), ...);
    return 0;
}

template<typename T, py::object T::*...Refs> py::custom_type_setup gc_keeps(bool clears)
{
    return py::custom_type_setup([clears](PyHeapTypeObject *heap) {
        heap->ht_type.tp_flags |= Py_TPFLAGS_HAVE_GC;
        heap->ht_type.tp_traverse = gc_traverse<T, Refs...>;
        heap->ht_type.tp_clear    = clears ? gc_clear<T, Refs...> : nullptr;
    });
}

struct PyResetContext
{
    mj_kdl::ResetOptions options;
    mj_kdl::ResetInfo    info;
};

mj_kdl::ToolFrameSpec to_cpp(const PyToolFrameSpec &src)
{
    mj_kdl::ToolFrameSpec out;
    out.tool_body = src.tool_body;
    out.tcp_site  = src.tcp_site;
    out.ft_sensors.reserve(src.ft_sensors.size());
    for (const auto &item : src.ft_sensors) {
        out.ft_sensors.push_back(mj_kdl::ForceTorqueSensorSpec{
          .name          = item.name,
          .force_sensor  = item.force_sensor,
          .torque_sensor = item.torque_sensor,
          .frame_site    = item.frame_site,
        });
    }
    return out;
}

mj_kdl::ToolFrameRef to_cpp(const PyToolFrameRef &src)
{
    mj_kdl::ToolFrameRef out;
    out.tool_body  = src.tool_body;
    out.tcp_site   = src.tcp_site;
    out.ft_sensors = src.ft_sensors;
    return out;
}

struct PyEnv : std::enable_shared_from_this<PyEnv>
{
    PySceneSpec spec;
    mj_kdl::Env env;
    py::object  reset_callback;        // Python callable invoked by reset(), or None
    py::object  state_edit_callback;   // Python callable for Env::on_state_edit, or None
    py::object  model_obj, data_obj;   // mujoco.MjModel / MjData the Env runs on
    py::object  next_model, next_data; // made by adopt during a (re)build, taken after it
    std::optional<py::error_already_set> hook_error; // raised once the C++ call has finished

    ~PyEnv() { close(); }

    void ensure_open() const
    {
        if (!env.model || !env.data) throw std::runtime_error("env is closed");
    }

    void wire_hooks()
    {
        env.on_state_edit = [this](mj_kdl::Env *) {
            py::gil_scoped_acquire gil;
            if (!state_edit_callback || state_edit_callback.is_none()) return;
            try {
                state_edit_callback();
            } catch (py::error_already_set &err) {
                if (!hook_error) hook_error = std::move(err);
            }
        };
        env.on_reset = [this](mj_kdl::ResetContext *ctx) {
            py::gil_scoped_acquire gil;
            if (!reset_callback || reset_callback.is_none()) return;
            try {
                reset_callback(PyResetContext{ *ctx->options, *ctx->info });
            } catch (py::error_already_set &err) {
                if (!hook_error) hook_error = std::move(err);
            }
        };
    }

    void raise_hook_error()
    {
        if (!hook_error) return;
        py::error_already_set err = std::move(*hook_error);
        hook_error.reset();
        throw err;
    }

    // The Env runs on mujoco-owned objects, so Python can call the mujoco API on the live state.
    void wire_adopt()
    {
        env.adopt = [this](mjModel *m, mjData *d) -> std::pair<mjModel *, mjData *> {
            py::gil_scoped_acquire gil;
            try {
                return copy_to_mujoco(m, d);
            } catch (const std::exception &err) {
                MJ_LOG_ERROR("the scene could not be handed to mujoco: " << err.what());
                return { nullptr, nullptr };
            }
        };
    }

    std::pair<mjModel *, mjData *> copy_to_mujoco(mjModel *m, mjData *d)
    {
        const int   size = mj_sizeModel(m);
        std::string mjb(static_cast<size_t>(size), '\0');
        mj_saveModel(m, nullptr, mjb.data(), size);
        py::module_ mujoco = py::module_::import("mujoco");
        py::dict    assets;
        assets["scene.mjb"] = py::bytes(mjb);
        py::object model    = mujoco.attr("MjModel").attr("from_binary_path")("scene.mjb", assets);
        py::object data     = mujoco.attr("MjData")(model);
        auto *am = reinterpret_cast<mjModel *>(model.attr("_address").cast<std::uintptr_t>());
        auto *ad = reinterpret_cast<mjData *>(data.attr("_address").cast<std::uintptr_t>());
        // An .mjb drops the compiler signature, which save_model_xml's mj_copyBack checks.
        am->signature = m->signature;
        mj_copyData(ad, m, d);
        mj_kdl::destroy_scene(m, d);
        next_model = std::move(model);
        next_data  = std::move(data);
        return { am, ad };
    }

    // After a (re)build returns, the new pair is in use and the old one can go.
    void take_next()
    {
        py::gil_scoped_acquire gil;
        model_obj = std::move(next_model);
        data_obj  = std::move(next_data);
    }

    static std::shared_ptr<PyEnv> build(const PySceneSpec &spec)
    {
        auto out           = std::shared_ptr<PyEnv>(new PyEnv());
        out->spec          = spec;
        SceneSpec cpp_spec = to_cpp(out->spec);
        out->wire_adopt();
        mj_kdl::Status s;
        {
            py::gil_scoped_release nogil;
            s = mj_kdl::init_env(&out->env, &cpp_spec);
        }
        if (!s) throw std::runtime_error(s.error);
        out->take_next();
        out->wire_hooks();
        return out;
    }

    // cleanup frees nothing of the adopted pair, so the mujoco objects are dropped after it.
    void close()
    {
        {
            py::gil_scoped_release nogil;
            mj_kdl::cleanup(&env);
        }
        model_obj           = py::object();
        data_obj            = py::object();
        reset_callback      = py::object();
        state_edit_callback = py::object();
    }

    std::shared_ptr<PyRobot> create_robot(
      const std::string     &base_body,
      const std::string     &tip_body,
      const std::string     &prefix,
      const PyToolFrameSpec *tool
    );

    std::shared_ptr<PyRobot> create_robot_from_chain(
      const KDL::Chain               &chain,
      const std::vector<std::string> &joint_names,
      const std::string              &prefix,
      const PyToolFrameSpec          *tool
    );

    std::shared_ptr<PyRobot> create_robot(
      const ElementRef     &base_body,
      const ElementRef     &tip_body,
      const PyToolFrameRef *tool
    );

    std::shared_ptr<PyRobot> create_robot_from_chain(
      const KDL::Chain              &chain,
      const std::vector<ElementRef> &joints,
      const PyToolFrameRef          *tool
    );

    std::string resolve(const ElementRef &ref) const
    {
        ensure_open();
        std::string name;
        if (mj_kdl::Status s = mj_kdl::resolve(&env.resolver, ref, &name); !s)
            throw std::runtime_error(s.error);
        return name;
    }

    mj_kdl::ResetInfo reset(const mj_kdl::ResetOptions *options)
    {
        ensure_open();
        mj_kdl::ResetInfo info;
        {
            py::gil_scoped_release nogil;
            info = mj_kdl::reset(&env, options);
        }
        raise_hook_error();
        return info;
    }

    // An EnvHooks::on_poll may reset the Env, so on_reset can fail here too; it may also rebuild
    // it (the viewer's Reload), and then the new mujoco objects are taken here.
    template<class Result> Result run_tick(Result (*tick)(mj_kdl::Env *))
    {
        ensure_open();
        Result result{};
        {
            py::gil_scoped_release nogil;
            result = tick(&env);
        }
        if (next_model) take_next();
        raise_hook_error();
        return result;
    }

    mj_kdl::RunState poll() { return run_tick(&mj_kdl::poll); }
    bool             step() { return run_tick(&mj_kdl::step); }

    void update()
    {
        ensure_open();
        py::gil_scoped_release nogil;
        mj_kdl::update(&env);
    }

    void add_trace_segment(
      const std::array<double, 3> &a,
      const std::array<double, 3> &b,
      const std::array<float, 4>  *rgba
    )
    {
        const KDL::Vector ka(a[0], a[1], a[2]);
        const KDL::Vector kb(b[0], b[1], b[2]);
        mj_kdl::add_trace_segment(&env, ka, kb, rgba ? rgba->data() : nullptr);
    }

    void add_overlay_arrow(
      const std::array<double, 3> &from,
      const std::array<double, 3> &dir,
      double                       length,
      const std::array<float, 4>  *rgba
    )
    {
        const KDL::Vector kfrom(from[0], from[1], from[2]);
        const KDL::Vector kdir(dir[0], dir[1], dir[2]);
        mj_kdl::add_overlay_arrow(&env, kfrom, kdir, length, rgba ? rgba->data() : nullptr);
    }

    // mujoco.MjvGeom exposes no address, so each one is made the way mujoco makes geoms.
    py::list overlay_geoms() const
    {
        py::module_ mujoco = py::module_::import("mujoco");
        py::list    out;
        for (const mjvGeom &g : mj_kdl::overlay_geoms(&env)) {
            py::object geom = mujoco.attr("MjvGeom")();
            mujoco.attr("mjv_initGeom")(
              geom,
              g.type,
              py::array_t<mjtNum>(
                3, std::array<mjtNum, 3>{ g.size[0], g.size[1], g.size[2] }.data()
              ),
              py::array_t<mjtNum>(3, std::array<mjtNum, 3>{ g.pos[0], g.pos[1], g.pos[2] }.data()),
              py::array_t<mjtNum>(
                9,
                std::array<mjtNum, 9>{ g.mat[0],
                                       g.mat[1],
                                       g.mat[2],
                                       g.mat[3],
                                       g.mat[4],
                                       g.mat[5],
                                       g.mat[6],
                                       g.mat[7],
                                       g.mat[8] }
                  .data()
              ),
              py::array_t<float>(4, g.rgba)
            );
            out.append(geom);
        }
        return out;
    }

    void add_object(const PySceneObject &object)
    {
        ensure_open();
        if (mj_kdl::Status s = mj_kdl::scene_add_object(&env, to_cpp(object)); !s)
            throw std::runtime_error(s.error);
        take_next();
        spec.objects.push_back(object);
    }

    void remove_object(const std::string &name)
    {
        ensure_open();
        if (mj_kdl::Status s = mj_kdl::scene_remove_object(&env, name); !s)
            throw std::runtime_error(s.error);
        take_next();
        const auto it = std::ranges::find(spec.objects, name, &PySceneObject::name);
        if (it != spec.objects.end()) spec.objects.erase(it);
    }

    void set_control_mode(int robot, CtrlMode mode)
    {
        ensure_open();
        mj_kdl::Status s;
        {
            py::gil_scoped_release nogil;
            s = mj_kdl::set_control_mode(&env, robot, mode);
        }
        if (!s) throw std::runtime_error(s.error);
    }

    py::object body_frame(const std::string &name)
    {
        ensure_open();
        KDL::Frame frame;
        bool       found = false;
        {
            py::gil_scoped_release nogil;
            found = mj_kdl::get_body_frame(&env, name.c_str(), &frame);
        }
        if (!found) throw std::runtime_error("body not found");
        return to_pykdl(frame);
    }

    py::object site_frame(const std::string &name)
    {
        ensure_open();
        KDL::Frame frame;
        bool       found = false;
        {
            py::gil_scoped_release nogil;
            found = mj_kdl::get_site_frame(&env, name.c_str(), &frame);
        }
        if (!found) throw std::runtime_error("site not found");
        return to_pykdl(frame);
    }

    void set_body_pose(
      const std::string           &name,
      const std::array<double, 3> &pos,
      const std::array<double, 4> *quat_xyzw
    )
    {
        ensure_open();
        py::gil_scoped_release nogil;
        mj_kdl::set_body_pose(
          &env, name.c_str(), pos.data(), quat_xyzw ? quat_xyzw->data() : nullptr
        );
    }

    void save_model_xml(const std::string &path) const
    {
        ensure_open();
        if (mj_kdl::Status s = mj_kdl::save_model_xml(env.model, path.c_str()); !s)
            throw std::runtime_error(s.error);
    }
};

struct PyRobot
{
    // The Python Env, declared before robot so the robot unregisters while the Env still exists.
    py::object    env_owner;
    mj_kdl::Robot robot;

    void ensure_active() const
    {
        if (!robot.model || !robot.data || robot.n_joints <= 0) {
            throw std::runtime_error("robot is closed");
        }
    }

    std::vector<std::pair<double, double>> joint_limits() const
    {
        ensure_active();
        return robot.joint_limits;
    }

    // PyKDL solvers keep a reference to their chain without keeping it alive, so no temporary.
    py::object kdl_chain(py::object self)
    {
        ensure_active();
        import_pykdl();
        return py::cast(&robot.chain, py::return_value_policy::reference_internal, self);
    }

    std::vector<std::string> ft_sensor_names() const
    {
        ensure_active();
        std::vector<std::string> out;
        out.reserve(robot.ft_sensors.size());
        for (const auto &sensor : robot.ft_sensors) out.push_back(sensor.name);
        return out;
    }

    py::object ft_sensor(const std::string &name) const
    {
        ensure_active();
        for (const auto &sensor : robot.ft_sensors)
            if (sensor.name == name) return to_pykdl(sensor.wrench);
        throw std::runtime_error("FT sensor not found: " + name);
    }

    void set_port(std::vector<double> mj_kdl::RobotPorts::*port, const std::vector<double> &values)
    {
        ensure_active();
        if (static_cast<int>(values.size()) != robot.n_joints) {
            throw std::invalid_argument(
              "expected " + std::to_string(robot.n_joints) + " joint values, got "
              + std::to_string(values.size())
            );
        }
        robot.*port = values;
    }
};

std::shared_ptr<PyRobot> PyEnv::create_robot(
  const std::string     &base_body,
  const std::string     &tip_body,
  const std::string     &prefix,
  const PyToolFrameSpec *tool
)
{
    ensure_open();
    auto out       = std::make_shared<PyRobot>();
    out->env_owner = py::cast(shared_from_this());
    mj_kdl::ToolFrameSpec cpp_tool;
    if (tool) cpp_tool = to_cpp(*tool);
    mj_kdl::Status s;
    {
        py::gil_scoped_release nogil;
        s = mj_kdl::init_robot_from_mjcf(
          &out->robot,
          &env,
          base_body.c_str(),
          tip_body.c_str(),
          prefix.c_str(),
          tool ? &cpp_tool : nullptr
        );
    }
    if (!s) throw std::runtime_error(s.error);
    return out;
}

std::shared_ptr<PyRobot> PyEnv::create_robot_from_chain(
  const KDL::Chain               &chain,
  const std::vector<std::string> &joint_names,
  const std::string              &prefix,
  const PyToolFrameSpec          *tool
)
{
    ensure_open();
    auto out       = std::make_shared<PyRobot>();
    out->env_owner = py::cast(shared_from_this());
    mj_kdl::ToolFrameSpec cpp_tool;
    if (tool) cpp_tool = to_cpp(*tool);
    mj_kdl::Status s;
    {
        py::gil_scoped_release nogil;
        s = mj_kdl::init_robot_from_chain(
          &out->robot, &env, chain, joint_names, prefix.c_str(), tool ? &cpp_tool : nullptr
        );
    }
    if (!s) throw std::runtime_error(s.error);
    return out;
}

std::shared_ptr<PyRobot> PyEnv::create_robot(
  const ElementRef     &base_body,
  const ElementRef     &tip_body,
  const PyToolFrameRef *tool
)
{
    ensure_open();
    auto out       = std::make_shared<PyRobot>();
    out->env_owner = py::cast(shared_from_this());
    mj_kdl::ToolFrameRef cpp_tool;
    if (tool) cpp_tool = to_cpp(*tool);
    mj_kdl::Status s;
    {
        py::gil_scoped_release nogil;
        s = mj_kdl::init_robot_from_mjcf(
          &out->robot, &env, base_body, tip_body, tool ? &cpp_tool : nullptr
        );
    }
    if (!s) throw std::runtime_error(s.error);
    return out;
}

std::shared_ptr<PyRobot> PyEnv::create_robot_from_chain(
  const KDL::Chain              &chain,
  const std::vector<ElementRef> &joints,
  const PyToolFrameRef          *tool
)
{
    ensure_open();
    auto out       = std::make_shared<PyRobot>();
    out->env_owner = py::cast(shared_from_this());
    mj_kdl::ToolFrameRef cpp_tool;
    if (tool) cpp_tool = to_cpp(*tool);
    mj_kdl::Status s;
    {
        py::gil_scoped_release nogil;
        s = mj_kdl::init_robot_from_chain(
          &out->robot, &env, chain, joints, tool ? &cpp_tool : nullptr
        );
    }
    if (!s) throw std::runtime_error(s.error);
    return out;
}

#ifdef MJ_KDL_PYTHON_VIEWER
// The C++ viewer on an Env; while it is closed, pace() does nothing and the queries are False.
// Calls drop the GIL: the window's thread never takes it, the Env's thread may wait on the window.
struct PyViewer
{
    mj_kdl::Viewer viewer;
    py::object     owner; // the Python Env, which keeps the Env alive while the window is open
    PyEnv         *env = nullptr;

    void open(const std::shared_ptr<PyEnv> &target, const std::string &title)
    {
        target->ensure_open();
        mj_kdl::Status s;
        {
            py::gil_scoped_release nogil;
            s = mj_kdl::open_viewer(&viewer, &target->env, title.c_str());
        }
        if (!s) throw std::runtime_error(s.error);
        owner = py::cast(target);
        env   = target.get();
    }

    void close()
    {
        {
            py::gil_scoped_release nogil;
            mj_kdl::cleanup(&viewer);
        }
        owner = py::object();
        env   = nullptr;
    }

    bool use_camera(const std::string &name)
    {
        if (!env) throw std::runtime_error("viewer is not open");
        env->ensure_open();
        py::gil_scoped_release nogil;
        return mj_kdl::use_camera(&viewer, env->env.model, name.empty() ? nullptr : name.c_str());
    }
};
#endif

#ifdef MJ_KDL_PYTHON_RENDER
// The C++ recorder on an Env: an MP4 through ffmpeg, or offscreen frames for render_rgb().
struct PyVideoRecorder
{
    mj_kdl::VideoRecorder recorder;
    py::object            owner; // the Python Env, which keeps the Env alive
    PyEnv                *env    = nullptr;
    bool                  active = false;
    int                   width  = 0;
    int                   height = 0;

    ~PyVideoRecorder() { close(); }

    // out_path empty: offscreen only, no video file.
    static std::shared_ptr<PyVideoRecorder> make(
      const std::shared_ptr<PyEnv> &target,
      const std::string            &out_path,
      int                           width,
      int                           height,
      int                           fps
    )
    {
        if (!target) throw std::runtime_error("env is null");
        target->ensure_open();
        mjModel *m   = target->env.model;
        auto     out = std::shared_ptr<PyVideoRecorder>(new PyVideoRecorder());
        out->owner   = py::cast(target);
        out->env     = target.get();
        const mj_kdl::Status s =
          out_path.empty()
            ? mj_kdl::init_offscreen(&out->recorder, m, width, height)
            : mj_kdl::init_video_recorder(&out->recorder, m, out_path.c_str(), width, height, fps);
        if (!s) throw std::runtime_error(s.error);
        out->active = true;
        out->width  = width;
        out->height = height;
        return out;
    }

    void ensure_open() const
    {
        if (!active || !env->env.model) throw std::runtime_error("recorder is closed");
    }

    py::array_t<std::uint8_t> render_rgb()
    {
        ensure_open();
        py::array_t<std::uint8_t> out({ height, width, 3 });
        std::uint8_t             *pixels = out.mutable_data();
        bool                      ok     = false;
        {
            py::gil_scoped_release nogil;
            ok = mj_kdl::render_rgb(&recorder, &env->env, pixels);
        }
        if (!ok) throw std::runtime_error("render_rgb failed");
        return out;
    }

    bool record_frame()
    {
        ensure_open();
        py::gil_scoped_release nogil;
        return mj_kdl::record_frame(&recorder, &env->env);
    }

    bool use_camera(const std::string &name)
    {
        ensure_open();
        if (name.empty()) {
            mjv_defaultFreeCamera(env->env.model, &recorder.cam);
            return true;
        }
        const int id = mj_name2id(env->env.model, mjOBJ_CAMERA, name.c_str());
        if (id < 0) return false;
        recorder.cam.type       = mjCAMERA_FIXED;
        recorder.cam.fixedcamid = id;
        return true;
    }

    void set_free_camera(
      double                       distance,
      double                       azimuth,
      double                       elevation,
      const std::array<double, 3> &lookat
    )
    {
        if (!active) throw std::runtime_error("recorder is closed");
        mjvCamera &cam = recorder.cam;
        cam.type       = mjCAMERA_FREE;
        cam.fixedcamid = -1;
        cam.distance   = distance;
        cam.azimuth    = azimuth;
        cam.elevation  = elevation;
        std::ranges::copy(lookat, cam.lookat);
    }

    void close()
    {
        if (!active) return;
        {
            py::gil_scoped_release nogil;
            mj_kdl::cleanup(&recorder);
        }
        active = false;
        owner  = py::object();
        env    = nullptr;
    }
};
#endif

} // namespace

PYBIND11_MODULE(_mj_kdl_wrapper, m)
{
    m.doc() = "Python bindings for mj_kdl_wrapper";
    // The package version pip knows, X.Y.Z; version() adds a development build's -dev+<commit>.
    const std::string_view build = mj_kdl::version();
    m.attr("__version__")        = std::string(build.substr(0, build.find('-')));
    m.def(
      "version",
      &mj_kdl::version,
      "The build's version: __version__, plus -dev+<commit>[.dirty] when not built from its tag."
    );
    m.def(
      "version_number",
      &mj_kdl::version_number,
      "The library's version as X * 1000000 + Y * 1000 + Z (0.6.0 is 6000)."
    );
    m.attr("__mujoco_version__") = mj_versionString();

    py::enum_<mj_kdl::LogLevel>(
      m, "LogLevel", "Log threshold: messages at or above it print; NONE prints nothing."
    )
      .value("INFO", mj_kdl::LogLevel::INFO)
      .value("WARN", mj_kdl::LogLevel::WARN)
      .value("ERROR", mj_kdl::LogLevel::ERROR)
      .value("NONE", mj_kdl::LogLevel::NONE);

    py::enum_<mj_kdl::RunState>(
      m, "RunState", "What Env.poll() says of the tick: compute and step, hold, or end the loop."
    )
      .value("Run", mj_kdl::RunState::Run)
      .value("Paused", mj_kdl::RunState::Paused)
      .value("Stopped", mj_kdl::RunState::Stopped);

    py::enum_<AttachKind>(m, "AttachKind")
      .value("World", AttachKind::World)
      .value("Body", AttachKind::Body)
      .value("Site", AttachKind::Site)
      .value("Frame", AttachKind::Frame);

    py::enum_<ElementKind>(m, "ElementKind")
      .value("Body", ElementKind::Body)
      .value("Joint", ElementKind::Joint)
      .value("Geom", ElementKind::Geom)
      .value("Site", ElementKind::Site)
      .value("Camera", ElementKind::Camera)
      .value("Actuator", ElementKind::Actuator)
      .value("Sensor", ElementKind::Sensor)
      .value("Frame", ElementKind::Frame);

    py::class_<ElementRef>(
      m,
      "ElementRef",
      "An element as its own MJCF authors it: instance id, authored name, kind. An empty "
      "instance names a scene element outside every instance by its scene name."
    )
      .def(
        py::init([](std::string instance, std::string name, ElementKind kind) {
            return ElementRef{ std::move(instance), std::move(name), kind };
        }),
        py::arg("instance"),
        py::arg("name"),
        py::arg("kind") = ElementKind::Body
      )
      .def_readwrite("instance", &ElementRef::instance, "ModelInstance.id; empty = the scene.")
      .def_readwrite("name", &ElementRef::name, "Name the instance's own MJCF gives the element.")
      .def_readwrite("kind", &ElementRef::kind, "Element kind.");

    py::enum_<Shape>(m, "Shape")
      .value("Unspecified", Shape::Unspecified)
      .value("BOX", Shape::BOX)
      .value("SPHERE", Shape::SPHERE)
      .value("CYLINDER", Shape::CYLINDER)
      .value("ELLIPSOID", Shape::ELLIPSOID)
      .value("MESH", Shape::MESH);

    py::enum_<Condim>(m, "Condim")
      .value("Tangential", Condim::Tangential)
      .value("Torsional", Condim::Torsional)
      .value("Rolling", Condim::Rolling);

    py::enum_<mj_kdl::Integrator>(m, "Integrator")
      .value("Robot", mj_kdl::Integrator::Robot)
      .value("Euler", mj_kdl::Integrator::Euler)
      .value("Implicit", mj_kdl::Integrator::Implicit)
      .value("ImplicitFast", mj_kdl::Integrator::ImplicitFast)
      .value("Discrete", mj_kdl::Integrator::Discrete);

    py::enum_<mj_kdl::Solver>(m, "Solver")
      .value("Robot", mj_kdl::Solver::Robot)
      .value("PGS", mj_kdl::Solver::PGS)
      .value("CG", mj_kdl::Solver::CG)
      .value("Newton", mj_kdl::Solver::Newton);

    py::enum_<CtrlMode>(m, "CtrlMode")
      .value("POSITION", CtrlMode::POSITION)
      .value("TORQUE", CtrlMode::TORQUE)
      .value("VELOCITY", CtrlMode::VELOCITY);

    py::class_<mj_kdl::CtrlModeSpec>(
      m, "CtrlModeSpec", "A control mode build_scene adds to a robot, on its own actuator group."
    )
      .def(
        py::init([](CtrlMode mode, std::vector<std::string> joints, double kv) {
            return mj_kdl::CtrlModeSpec{ mode, std::move(joints), kv };
        }),
        py::arg("mode")   = CtrlMode::TORQUE,
        py::arg("joints") = std::vector<std::string>{},
        py::arg("kv")     = 0.0
      )
      .def_readwrite("mode", &mj_kdl::CtrlModeSpec::mode)
      .def_readwrite(
        "joints", &mj_kdl::CtrlModeSpec::joints, "Joints to give the mode; empty = all actuated."
      )
      .def_readwrite("kv", &mj_kdl::CtrlModeSpec::kv, "VELOCITY actuator gain [N m s/rad].");

    py::class_<PyAttachTarget>(
      m,
      "AttachTarget",
      "Placement target in an accumulated scene spec. World is the default; other kinds use name."
    )
      .def(
        py::init([](AttachKind kind, const std::string &name) {
            PyAttachTarget out;
            out.kind = kind;
            out.name = name;
            return out;
        }),
        py::arg("kind") = AttachKind::World,
        py::arg("name") = ""
      )
      .def_readwrite("kind", &PyAttachTarget::kind, "Target kind: World, Body, Site, or Frame.")
      .def_readwrite("name", &PyAttachTarget::name, "Element name; ignored for World targets.");

    py::class_<PyAttachmentSpec>(
      m, "AttachmentSpec", "MJCF attachment applied to a robot root or a prior attachment."
    )
      .def(py::init<>())
      .def_readwrite("mjcf_path", &PyAttachmentSpec::mjcf_path, "Attachment MJCF path.")
      .def_readwrite(
        "attach_to", &PyAttachmentSpec::attach_to, "Parent element for this attachment."
      )
      .def_readwrite(
        "prefix", &PyAttachmentSpec::prefix, "Name prefix to avoid model element collisions."
      )
      .def_readwrite(
        "pos", &PyAttachmentSpec::pos, "Position offset in the parent frame, in meters."
      )
      .def_readwrite("quat", &PyAttachmentSpec::quat, "Orientation offset [x, y, z, w].")
      .def_readwrite(
        "modes", &PyAttachmentSpec::modes, "Control modes for its own joints; [] = native only."
      )
      .def_readwrite(
        "contact_exclusions",
        &PyAttachmentSpec::contact_exclusions,
        "Body-name pairs registered as MuJoCo contact exclusions."
      );

    py::class_<PyRobotSpec>(
      m, "RobotSpec", "Robot root MJCF plus placement and ordered attachment specs."
    )
      .def(py::init<>())
      .def_readwrite("path", &PyRobotSpec::path, "Root robot MJCF path.")
      .def_readwrite("prefix", &PyRobotSpec::prefix, "Name prefix for multi-robot scenes.")
      .def_readwrite("attach_to", &PyRobotSpec::attach_to, "Placement parent; defaults to world.")
      .def_readwrite("pos", &PyRobotSpec::pos, "Placement offset in the parent frame, in meters.")
      .def_readwrite("quat", &PyRobotSpec::quat, "Placement orientation offset [x, y, z, w].")
      .def_readwrite("attachments", &PyRobotSpec::attachments, "Ordered attachment chain.")
      .def_readwrite(
        "modes", &PyRobotSpec::modes, "Extra control modes; default [TORQUE], [] = native only."
      );

    py::class_<PyModelInstance>(
      m,
      "ModelInstance",
      "One MJCF model composed straight into the scene, its elements in the namespace of its id; "
      "Env.resolve() gives their names."
    )
      .def(py::init<>())
      .def_readwrite("id", &PyModelInstance::id, "Unique, non-empty, free of '/'.")
      .def_readwrite("mjcf_path", &PyModelInstance::mjcf_path, "The model's MJCF path.")
      .def_readwrite(
        "parent",
        &PyModelInstance::parent,
        "Body, site or frame to mount on, of an earlier instance or the scene; None = world."
      )
      .def_readwrite("pos", &PyModelInstance::pos, "Offset in the parent frame, in meters.")
      .def_readwrite("quat", &PyModelInstance::quat, "Orientation offset [x, y, z, w].")
      .def_readwrite(
        "modes", &PyModelInstance::modes, "Control modes for its own joints; [] = native only."
      )
      .def_readwrite(
        "free",
        &PyModelInstance::free,
        "Add a freejoint 'free' to a root without a joint; needs parent None."
      )
      .def_readwrite(
        "contact_exclusions",
        &PyModelInstance::contact_exclusions,
        "Body ElementRef pairs, of any instances, excluded from contact."
      );

    py::class_<PySceneObject>(
      m,
      "SceneObject",
      "MJCF asset or primitive object placed in a scene. A primitive needs size, and mass and "
      "friction unless fixed; what it leaves unset takes MuJoCo's default."
    )
      .def(py::init<>())
      .def_readwrite("name", &PySceneObject::name, "Object name.")
      .def_readwrite("mjcf_path", &PySceneObject::mjcf_path, "Optional MJCF asset path.")
      .def_readwrite(
        "prefix",
        &PySceneObject::prefix,
        "Prepended to the asset's element names; empty = as authored."
      )
      .def_readwrite("attach_to", &PySceneObject::attach_to, "Placement parent; defaults to world.")
      .def_readwrite("shape", &PySceneObject::shape, "Primitive shape when mjcf_path is empty.")
      .def_readwrite(
        "mesh_path", &PySceneObject::mesh_path, "Mesh file of a MESH primitive; size is its scale."
      )
      .def_readwrite(
        "size", &PySceneObject::size, "Required primitive size: dimensions, or a MESH's scale."
      )
      .def_readwrite("pos", &PySceneObject::pos, "Placement offset in the parent frame, in meters.")
      .def_readwrite("quat", &PySceneObject::quat, "Placement orientation offset [x, y, z, w].")
      .def_readwrite(
        "rgba", &PySceneObject::rgba, "Color; unset is MuJoCo's default; on an asset, recolors it."
      )
      .def_readwrite(
        "fixed", &PySceneObject::fixed, "If true, primitives are welded to their parent."
      )
      .def_readwrite(
        "mass", &PySceneObject::mass, "Primitive mass in kilograms; required unless fixed."
      )
      .def_readwrite("condim", &PySceneObject::condim, "MuJoCo contact friction dimensionality.")
      .def_readwrite(
        "friction",
        &PySceneObject::friction,
        "Primitive [slide, spin, roll]; required unless fixed."
      )
      .def_readwrite(
        "contype", &PySceneObject::contype, "Primitive's collision bitmask; MuJoCo's default 1."
      )
      .def_readwrite(
        "conaffinity",
        &PySceneObject::conaffinity,
        "Primitive's collision bitmask; MuJoCo's default 1."
      )
      .def_readwrite("group", &PySceneObject::group, "Primitive's geom group; MuJoCo's default 0.");

    py::class_<PySiteSpec>(m, "SiteSpec", "A frame marked on a body of the assembled scene.")
      .def(py::init<>())
      .def_readwrite(
        "instance", &PySiteSpec::instance, "ModelInstance id the body is in; empty = a scene name."
      )
      .def_readwrite("body", &PySiteSpec::body, "Body to add the site to, by name.")
      .def_readwrite(
        "name", &PySiteSpec::name, "Site name, in the instance's namespace when instance is set."
      )
      .def_readwrite("pos", &PySiteSpec::pos, "Offset in the body frame, in meters.")
      .def_readwrite("quat", &PySiteSpec::quat, "Orientation in the body frame [x, y, z, w].")
      .def_readwrite("size", &PySiteSpec::size, "Marker sphere radius, in meters.")
      .def_readwrite("group", &PySiteSpec::group, "Visibility group of the marker.");

    py::class_<PyCameraSpec>(
      m,
      "CameraSpec",
      "Named camera on a body, or in the world when body is empty. pos and fovy are required."
    )
      .def(py::init<>())
      .def_readwrite(
        "name",
        &PyCameraSpec::name,
        "Camera name, in the instance's namespace when instance is set."
      )
      .def_readwrite(
        "instance",
        &PyCameraSpec::instance,
        "ModelInstance id of the anchor body; empty = a scene name."
      )
      .def_readwrite("body", &PyCameraSpec::body, "Anchor body name; empty means the worldbody.")
      .def_readwrite(
        "pos", &PyCameraSpec::pos, "Required position in the anchor body's frame, in meters."
      )
      .def_readwrite("quat", &PyCameraSpec::quat, "Orientation [x, y, z, w].")
      .def_readwrite("fovy", &PyCameraSpec::fovy, "Required vertical field of view, in degrees.");

    py::class_<PySceneSpec>(
      m, "SceneSpec", "Full scene description. timestep and use_stage are required."
    )
      .def(py::init<>())
      .def_readwrite("robots", &PySceneSpec::robots, "Robot specs to add to the scene.")
      .def_readwrite(
        "timestep", &PySceneSpec::timestep, "Required MuJoCo physics timestep in seconds."
      )
      .def_readwrite(
        "gravity", &PySceneSpec::gravity, "Required gravitational field in world axes, m/s^2."
      )
      .def_readwrite(
        "use_stage",
        &PySceneSpec::use_stage,
        "Required: build on a stage (floor, sky, lights), or on an empty world."
      )
      .def_readwrite(
        "stage", &PySceneSpec::stage, "Stage MJCF path; empty uses the bundled default stage."
      )
      .def_readwrite(
        "floor_z", &PySceneSpec::floor_z, "Added to the height of the stage's planes [m]."
      )
      .def_readwrite(
        "speculative_contacts",
        &PySceneSpec::speculative_contacts,
        "MuJoCo's speculative flag: contacts before an impact, so fast geoms do not tunnel."
      )
      .def_readwrite(
        "integrator",
        &PySceneSpec::integrator,
        "MuJoCo integrator; Integrator.Robot keeps the first robot's. Cloth needs Discrete."
      )
      .def_readwrite(
        "solver", &PySceneSpec::solver, "MuJoCo solver; Solver.Robot keeps the first robot's."
      )
      .def_readwrite("objects", &PySceneSpec::objects, "Scene objects and fixtures.")
      .def_readwrite("sites", &PySceneSpec::sites, "Frames to mark on the scene's bodies.")
      .def_readwrite("cameras", &PySceneSpec::cameras, "Named fixed world cameras.")
      .def_readwrite(
        "instances",
        &PySceneSpec::instances,
        "ModelInstances, composed after objects and robots, in order."
      );

    py::class_<PyForceTorqueSensorSpec>(
      m, "ForceTorqueSensorSpec", "Logical FT sensor backed by MuJoCo force and torque sensors."
    )
      .def(py::init<>())
      .def_readwrite("name", &PyForceTorqueSensorSpec::name, "Logical wrapper sensor name.")
      .def_readwrite(
        "force_sensor",
        &PyForceTorqueSensorSpec::force_sensor,
        "MuJoCo force sensor name; defaults to '<name>_force'."
      )
      .def_readwrite(
        "torque_sensor",
        &PyForceTorqueSensorSpec::torque_sensor,
        "MuJoCo torque sensor name; defaults to '<name>_torque'."
      )
      .def_readwrite(
        "frame_site",
        &PyForceTorqueSensorSpec::frame_site,
        "Optional MuJoCo site that defines the sensor frame."
      );

    py::class_<PyToolFrameSpec>(
      m, "ToolFrameSpec", "Optional tool mass/TCP description for building the robot KDL chain."
    )
      .def(py::init<>())
      .def_readwrite(
        "tool_body", &PyToolFrameSpec::tool_body, "Root body of tool subtree to lump into dynamics."
      )
      .def_readwrite(
        "tcp_site", &PyToolFrameSpec::tcp_site, "MuJoCo site used as the terminal TCP frame."
      )
      .def_readwrite(
        "ft_sensors",
        &PyToolFrameSpec::ft_sensors,
        "Logical force-torque sensors attached to this robot."
      );

    py::class_<mj_kdl::ForceTorqueSensorRef>(
      m, "ForceTorqueSensorRef", "ForceTorqueSensorSpec by element reference, of any instances."
    )
      .def(py::init<>())
      .def_readwrite("name", &mj_kdl::ForceTorqueSensorRef::name, "Logical wrapper sensor name.")
      .def_readwrite(
        "force_sensor", &mj_kdl::ForceTorqueSensorRef::force_sensor, "Sensor ElementRef."
      )
      .def_readwrite(
        "torque_sensor", &mj_kdl::ForceTorqueSensorRef::torque_sensor, "Sensor ElementRef."
      )
      .def_readwrite(
        "frame_site",
        &mj_kdl::ForceTorqueSensorRef::frame_site,
        "Optional Site ElementRef that defines the sensor frame."
      );

    py::class_<PyToolFrameRef>(
      m, "ToolFrameRef", "ToolFrameSpec by element reference, so a tool may span instances."
    )
      .def(py::init<>())
      .def_readwrite("tool_body", &PyToolFrameRef::tool_body, "Optional Body ElementRef.")
      .def_readwrite("tcp_site", &PyToolFrameRef::tcp_site, "Optional Site ElementRef.")
      .def_readwrite(
        "ft_sensors", &PyToolFrameRef::ft_sensors, "Logical force-torque sensors of the robot."
      );

    py::class_<mj_kdl::ResetOptions>(m, "ResetOptions")
      .def(py::init<>())
      .def_readwrite("keyframe", &mj_kdl::ResetOptions::keyframe)
      .def_readwrite("use_keyframe", &mj_kdl::ResetOptions::use_keyframe);

    py::class_<mj_kdl::ResetInfo>(m, "ResetInfo")
      .def_readonly("used_keyframe", &mj_kdl::ResetInfo::used_keyframe)
      .def_readonly("keyframe", &mj_kdl::ResetInfo::keyframe);

    py::class_<PyResetContext>(
      m, "ResetContext", "A copy of the reset's options and result, passed to Env.on_reset."
    )
      .def_readonly("options", &PyResetContext::options, "Reset options that triggered this reset.")
      .def_readonly("info", &PyResetContext::info, "Reset result (keyframe used, etc.).");

    py::class_<PyRobot, std::shared_ptr<PyRobot>>(
      m,
      "Robot",
      "Robot registered with an Env and backed by a wrapper-built KDL chain.",
      gc_keeps<PyRobot, &PyRobot::env_owner>(false)
    )
      .def(
        "set_joint_pos",
        [](PyRobot &self, const py::object &q) {
            self.ensure_active();
            const KDL::JntArray    joints = to_jnt_array(q, self.robot.n_joints);
            py::gil_scoped_release nogil;
            mj_kdl::set_joint_pos(&self.robot, joints);
        },
        py::arg("q"),
        "Write MuJoCo joint positions; frames read afterwards follow them."
      )
      .def(
        "kdl_chain",
        [](py::object self) { return self.cast<PyRobot &>().kdl_chain(self); },
        "The robot's own chain as a PyKDL.Chain, valid while the robot lives."
      )
      .def_property_readonly(
        "ft_sensor_names",
        &PyRobot::ft_sensor_names,
        "Configured logical force-torque sensor names."
      )
      .def(
        "ft_sensor",
        &PyRobot::ft_sensor,
        py::arg("name"),
        "Return the latest measured force-torque sensor value as a PyKDL.Wrench."
      )
      .def_property(
        "ctrl_mode",
        [](const PyRobot &self) {
            self.ensure_active();
            return self.robot.ctrl_mode;
        },
        [](PyRobot &self, CtrlMode mode) {
            self.ensure_active();
            self.robot.ctrl_mode = mode;
        }
      )
      .def_property(
        "paused",
        [](const PyRobot &self) {
            self.ensure_active();
            return self.robot.paused;
        },
        [](PyRobot &self, bool paused) {
            self.ensure_active();
            self.robot.paused = paused;
        }
      )
      .def_property_readonly(
        "n_joints",
        [](const PyRobot &self) {
            self.ensure_active();
            return self.robot.n_joints;
        }
      )
      .def_property_readonly(
        "joint_names",
        [](const PyRobot &self) {
            self.ensure_active();
            return self.robot.joint_names;
        }
      )
      .def_property_readonly("joint_limits", &PyRobot::joint_limits)
      .def_property(
        "jnt_pos_msr",
        [](const PyRobot &self) {
            self.ensure_active();
            return read_only_array<double>(self.robot.jnt_pos_msr);
        },
        [](PyRobot &self, const std::vector<double> &values) {
            self.set_port(&mj_kdl::RobotPorts::jnt_pos_msr, values);
        }
      )
      .def_property(
        "jnt_vel_msr",
        [](const PyRobot &self) {
            self.ensure_active();
            return read_only_array<double>(self.robot.jnt_vel_msr);
        },
        [](PyRobot &self, const std::vector<double> &values) {
            self.set_port(&mj_kdl::RobotPorts::jnt_vel_msr, values);
        }
      )
      .def_property(
        "jnt_trq_msr",
        [](const PyRobot &self) {
            self.ensure_active();
            return read_only_array<double>(self.robot.jnt_trq_msr);
        },
        [](PyRobot &self, const std::vector<double> &values) {
            self.set_port(&mj_kdl::RobotPorts::jnt_trq_msr, values);
        }
      )
      .def_property(
        "jnt_pos_cmd",
        [](const PyRobot &self) {
            self.ensure_active();
            return read_only_array<double>(self.robot.jnt_pos_cmd);
        },
        [](PyRobot &self, const std::vector<double> &values) {
            self.set_port(&mj_kdl::RobotPorts::jnt_pos_cmd, values);
        }
      )
      .def_property(
        "jnt_vel_cmd",
        [](const PyRobot &self) {
            self.ensure_active();
            return read_only_array<double>(self.robot.jnt_vel_cmd);
        },
        [](PyRobot &self, const std::vector<double> &values) {
            self.set_port(&mj_kdl::RobotPorts::jnt_vel_cmd, values);
        }
      )
      .def_property(
        "jnt_trq_cmd",
        [](const PyRobot &self) {
            self.ensure_active();
            return read_only_array<double>(self.robot.jnt_trq_cmd);
        },
        [](PyRobot &self, const std::vector<double> &values) {
            self.set_port(&mj_kdl::RobotPorts::jnt_trq_cmd, values);
        }
      )
      .def_property_readonly(
        "jnt_saturated",
        [](const PyRobot &self) {
            self.ensure_active();
            return read_only_array<bool>(self.robot.jnt_saturated);
        }
      )
      .def(
        "set_control_mode",
        [](PyRobot &self, CtrlMode mode) {
            self.ensure_active();
            mj_kdl::Status s;
            {
                py::gil_scoped_release nogil;
                s = mj_kdl::set_control_mode(&self.robot, mode);
            }
            if (!s) throw std::runtime_error(s.error);
        },
        py::arg("mode"),
        "Switch mode without a jump: seeds the new mode's commands from the current state."
      )
      .def_property(
        "name",
        [](const PyRobot &self) { return self.robot.name; },
        [](PyRobot &self, std::string name) { self.robot.name = std::move(name); },
        "Set by the caller, before or after init; the viewer shows it."
      )
      .def_property_readonly(
        "has_tcp_frame",
        [](const PyRobot &self) {
            self.ensure_active();
            return self.robot.has_tcp_frame;
        },
        "Whether an authored TCP site terminates the KDL chain."
      )
      .def_property_readonly(
        "tcp_site",
        [](const PyRobot &self) {
            self.ensure_active();
            return self.robot.tcp_site;
        },
        "Name of the TCP site, or empty if none."
      )
      .def(
        "joint_force_limits",
        [](const PyRobot &self, double fallback) {
            self.ensure_active();
            return read_only_array<double>(mj_kdl::joint_force_limits(&self.robot, fallback));
        },
        py::arg("fallback") = 1e6,
        "Per-joint force/torque limit of the active mode's actuators; fallback where unlimited."
      )
      .def_property_readonly(
        "tip_T_tcp",
        [](const PyRobot &self) {
            self.ensure_active();
            return to_pykdl(self.robot.tip_T_tcp);
        },
        "Transform from the KDL tip frame to the TCP frame as a PyKDL.Frame."
      );

    py::class_<PyEnv, std::shared_ptr<PyEnv>>(
      m,
      "Env",
      "The simulation: compiled scene and its robots. View it with Viewer, record or render it "
      "with VideoRecorder.",
      gc_keeps<PyEnv, &PyEnv::reset_callback, &PyEnv::state_edit_callback>(true)
    )
      .def_static("build", &PyEnv::build, py::arg("spec"), "Build an environment from a SceneSpec.")
      .def("close", &PyEnv::close, "Free the model; robots become closed.")
      .def_property_readonly(
        "model",
        [](const PyEnv &self) {
            self.ensure_open();
            return self.model_obj;
        },
        "The live mujoco.MjModel; a new object after add_object()/remove_object()."
      )
      .def_property_readonly(
        "data",
        [](const PyEnv &self) {
            self.ensure_open();
            return self.data_obj;
        },
        "The live mujoco.MjData; a new object after add_object()/remove_object()."
      )
      .def("__enter__", [](const std::shared_ptr<PyEnv> &self) { return self; })
      .def("__exit__", [](PyEnv &self, const py::args &) { self.close(); })
      .def(
        "create_robot",
        [](
          const std::shared_ptr<PyEnv> &self,
          const std::string            &base_body,
          const std::string            &tip_body,
          const std::string            &prefix,
          const py::object             &tool
        ) {
            if (tool.is_none()) return self->create_robot(base_body, tip_body, prefix, nullptr);
            auto cpp_tool = tool.cast<PyToolFrameSpec>();
            return self->create_robot(base_body, tip_body, prefix, &cpp_tool);
        },
        py::arg("base_body"),
        py::arg("tip_body"),
        py::arg("prefix") = "",
        py::arg("tool")   = py::none(),
        "Create a robot and register it with this environment. prefix is prepended to every "
        "name it resolves: bodies, tool body, TCP site, F/T sensors."
      )
      .def(
        "create_robot_from_chain",
        [](
          const std::shared_ptr<PyEnv>   &self,
          const py::object               &chain,
          const std::vector<std::string> &joint_names,
          const std::string              &prefix,
          const py::object               &tool
        ) {
            const auto cpp_chain = chain.cast<KDL::Chain>();
            if (tool.is_none())
                return self->create_robot_from_chain(cpp_chain, joint_names, prefix, nullptr);
            auto cpp_tool = tool.cast<PyToolFrameSpec>();
            return self->create_robot_from_chain(cpp_chain, joint_names, prefix, &cpp_tool);
        },
        py::arg("chain"),
        py::arg("joint_names"),
        py::arg("prefix") = "",
        py::arg("tool")   = py::none(),
        "Register a robot driven by a given PyKDL.Chain; joint_names are the MuJoCo joints in "
        "chain order. The chain is used as is (no tool inertia lumped); tool only names FT "
        "sensors."
      )
      .def(
        "create_robot_by_ref",
        [](
          const std::shared_ptr<PyEnv> &self,
          const ElementRef             &base_body,
          const ElementRef             &tip_body,
          const PyToolFrameRef         *tool
        ) { return self->create_robot(base_body, tip_body, tool); },
        py::arg("base_body"),
        py::arg("tip_body"),
        py::arg("tool") = py::none(),
        "create_robot by ElementRef: base, tip and tool elements may lie in different instances."
      )
      .def(
        "create_robot_from_chain_by_ref",
        [](
          const std::shared_ptr<PyEnv>  &self,
          const py::object              &chain,
          const std::vector<ElementRef> &joints,
          const PyToolFrameRef          *tool
        ) { return self->create_robot_from_chain(chain.cast<KDL::Chain>(), joints, tool); },
        py::arg("chain"),
        py::arg("joints"),
        py::arg("tool") = py::none(),
        "create_robot_from_chain by ElementRef: joints are Joint references in chain order."
      )
      .def(
        "resolve",
        &PyEnv::resolve,
        py::arg("ref"),
        "The MuJoCo name ref has in this scene; raises naming ref when it does not resolve."
      )
      .def(
        "poll",
        &PyEnv::poll,
        "Open a tick: carry out the viewer's actions and say whether it runs. The step() after it "
        "takes the answer; a step() without one polls itself."
      )
      .def("step", &PyEnv::step, "Advance one timestep. step() never sleeps.")
      .def(
        "update", &PyEnv::update, "One control cycle: read every robot, then apply its commands."
      )
      .def(
        "clear_trace",
        [](PyEnv &self) { mj_kdl::clear_trace(&self.env); },
        "Remove every overlay geom: segments and arrows."
      )
      .def(
        "add_trace_segment",
        [](
          PyEnv                       &self,
          const std::array<double, 3> &a,
          const std::array<double, 3> &b,
          const py::object            &rgba
        ) {
            if (rgba.is_none()) {
                self.add_trace_segment(a, b, nullptr);
                return;
            }
            auto color = rgba.cast<std::array<float, 4>>();
            self.add_trace_segment(a, b, &color);
        },
        py::arg("a"),
        py::arg("b"),
        py::arg("rgba") = py::none(),
        "Add an overlay line segment in world coordinates [m]."
      )
      .def(
        "add_overlay_arrow",
        [](
          PyEnv                       &self,
          const std::array<double, 3> &from,
          const std::array<double, 3> &dir,
          double                       length,
          const py::object            &rgba
        ) {
            if (rgba.is_none()) {
                self.add_overlay_arrow(from, dir, length, nullptr);
                return;
            }
            auto color = rgba.cast<std::array<float, 4>>();
            self.add_overlay_arrow(from, dir, length, &color);
        },
        py::arg("from_"),
        py::arg("dir"),
        py::arg("length"),
        py::arg("rgba") = py::none(),
        "Add an overlay arrow from a point along dir, length [m] long, in world coordinates."
      )
      .def_property(
        "overlay_max_geoms",
        [](const PyEnv &self) { return self.env.overlay_max_geoms; },
        [](PyEnv &self, std::size_t value) { self.env.overlay_max_geoms = value; },
        "Overlay geoms beyond this many are dropped."
      )
      .def_property(
        "overlay_rgba",
        [](const PyEnv &self) { return self.env.overlay_rgba; },
        [](PyEnv &self, const std::array<float, 4> &value) { self.env.overlay_rgba = value; },
        "Overlay colour [r, g, b, a] when a call gives none."
      )
      .def(
        "overlay_geoms",
        &PyEnv::overlay_geoms,
        "The overlay geoms as mujoco.MjvGeom; Viewer and VideoRecorder draw them themselves."
      )
      .def(
        "reset",
        [](PyEnv &self, const py::object &options) {
            std::optional<mj_kdl::ResetOptions> cpp_options;
            if (!options.is_none()) cpp_options = options.cast<mj_kdl::ResetOptions>();
            return self.reset(cpp_options ? &*cpp_options : nullptr);
        },
        py::arg("options") = py::none(),
        "Reset MuJoCo state, re-seed every robot, then call on_reset; what it moves is read back."
      )
      .def(
        "add_object",
        &PyEnv::add_object,
        py::arg("object"),
        py::call_guard<py::gil_scoped_release>(),
        "Rebuild with an added object; robots and scene slots follow the new model."
      )
      .def(
        "set_control_mode",
        &PyEnv::set_control_mode,
        py::arg("robot"),
        py::arg("mode"),
        "Switch robot (its SceneSpec.robots index) to mode, for robots driven without a Robot."
      )
      .def(
        "remove_object",
        &PyEnv::remove_object,
        py::arg("name"),
        py::call_guard<py::gil_scoped_release>(),
        "Rebuild without the named object; robots and scene slots follow the new model."
      )
      .def_property(
        "on_reset",
        [](const PyEnv &self) {
            return self.reset_callback ? self.reset_callback : py::object(py::none());
        },
        [](PyEnv &self, const py::object &cb) {
            if (!cb.is_none() && !PyCallable_Check(cb.ptr())) {
                throw std::invalid_argument("on_reset must be callable or None");
            }
            self.reset_callback = cb;
        },
        "Callable invoked by reset() after every robot is re-seeded; what it moves is read back. "
        "Receives a ResetContext; an exception it raises comes out of reset(), poll() or step()."
      )
      .def_property(
        "on_state_edit",
        [](const PyEnv &self) {
            return self.state_edit_callback ? self.state_edit_callback : py::object(py::none());
        },
        [](PyEnv &self, const py::object &cb) {
            if (!cb.is_none() && !PyCallable_Check(cb.ptr())) {
                throw std::invalid_argument("on_state_edit must be callable or None");
            }
            self.state_edit_callback = cb;
        },
        "Callable without arguments, invoked when a user loads a frame of the viewer's history or "
        "edits its State panel; an exception it raises comes out of poll() or step()."
      )
      .def(
        "body_frame",
        &PyEnv::body_frame,
        py::arg("name"),
        "Return a body world pose as PyKDL.Frame."
      )
      .def(
        "site_frame",
        &PyEnv::site_frame,
        py::arg("name"),
        "Return a site world pose as PyKDL.Frame."
      )
      .def(
        "set_body_pose",
        [](
          PyEnv                       &self,
          const std::string           &name,
          const std::array<double, 3> &pos,
          const py::object            &quat
        ) {
            if (quat.is_none()) return self.set_body_pose(name, pos, nullptr);
            auto q = quat.cast<std::array<double, 4>>();
            return self.set_body_pose(name, pos, &q);
        },
        py::arg("name"),
        py::arg("pos"),
        py::arg("quat") = py::none(),
        "Set a free body pose (position and optional xyzw quaternion)."
      )
      .def(
        "save_model_xml",
        &PyEnv::save_model_xml,
        py::arg("path"),
        "Save the compiled model to an MJCF XML file."
      )
      .def_property_readonly(
        "spec",
        [](const PyEnv &self) { return self.spec; },
        "A copy of the SceneSpec the Env runs, with objects added or removed since build()."
      );

#ifdef MJ_KDL_PYTHON_VIEWER
    py::enum_<mj_kdl::ViewerTheme>(m, "ViewerTheme", "MuJoCo Studio's three GUI themes.")
      .value("Light", mj_kdl::ViewerTheme::Light)
      .value("Dark", mj_kdl::ViewerTheme::Dark)
      .value("Classic", mj_kdl::ViewerTheme::Classic);

    py::class_<PyViewer>(
      m,
      "Viewer",
      "The C++ MuJoCo Studio viewer on an Env: open() it, then env.step() and pace() as in C++. "
      "Its pause, reset, perturbation and edits reach the Env inside env.step(), which returns "
      "False once the window is closed.",
      gc_keeps<PyViewer, &PyViewer::owner>(false)
    )
      .def(py::init<>())
      .def(
        "open",
        &PyViewer::open,
        py::arg("env"),
        py::arg("title") = "MuJoCo",
        "Open the window on env; raises when there is no display."
      )
      .def("close", &PyViewer::close, "Close the window.")
      .def("__enter__", [](PyViewer &self) -> PyViewer & { return self; })
      .def("__exit__", [](PyViewer &self, const py::args &) { self.close(); })
      .def(
        "is_running",
        [](const PyViewer &self) { return mj_kdl::is_running(&self.viewer); },
        "True while the window is open."
      )
      .def(
        "pace",
        [](PyViewer &self) {
            py::gil_scoped_release nogil;
            mj_kdl::pace_realtime(&self.viewer);
        },
        "Sleep out one timestep at the viewer's real-time factor; nothing while it is closed."
      )
      .def(
        "key_pressed",
        [](const PyViewer &self, int key) { return mj_kdl::key_pressed(&self.viewer, key); },
        py::arg("key"),
        "True while the key (an ImGuiKey code, as in imgui.h) is held in the window."
      )
      .def(
        "capture_key",
        [](PyViewer &self, int key, bool capture) {
            mj_kdl::capture_key(&self.viewer, key, capture);
        },
        py::arg("key"),
        py::arg("capture") = true,
        "Claim an ImGuiKey code so the viewer's own bindings leave it alone; False gives it back."
      )
      .def(
        "use_camera",
        &PyViewer::use_camera,
        py::arg("name") = "",
        "Switch to a named model camera; an empty name returns to the free camera."
      )
      .def(
        "set_free_camera",
        [](
          PyViewer                    &self,
          double                       distance,
          double                       azimuth,
          double                       elevation,
          const std::array<double, 3> &lookat
        ) { mj_kdl::set_free_camera(&self.viewer, distance, azimuth, elevation, lookat); },
        py::arg("distance"),
        py::arg("azimuth"),
        py::arg("elevation"),
        py::arg("lookat") = std::array<double, 3>{ 0.0, 0.0, 0.0 },
        "Configure the free camera: distance [m], azimuth and elevation [deg], lookat [m]."
      )
      .def_property(
        "realtime_factor",
        [](const PyViewer &self) { return self.viewer.realtime_factor; },
        [](PyViewer &self, double value) {
            if (value < 0.0) throw std::invalid_argument("realtime_factor must be >= 0");
            self.viewer.realtime_factor = value;
        },
        "pace()'s speed: 1.0 real time, 0.5 half speed, 0.0 uncapped; the window's slider sets it."
      )
      .def_property(
        "paused",
        [](const PyViewer &self) { return self.viewer.paused; },
        [](PyViewer &self, bool value) { self.viewer.paused = value; },
        "Set before open() to open paused; while open, env.step() keeps it equal to the window's "
        "pause."
      )
      .def_property_readonly(
        "fps", [](const PyViewer &self) { return self.viewer.fps; }, "The window's frame rate."
      )
      // Read by open(); later changes reach the next window.
      .def_property(
        "window_width",
        [](const PyViewer &self) { return self.viewer.window_width; },
        [](PyViewer &self, int v) { self.viewer.window_width = v; }
      )
      .def_property(
        "window_height",
        [](const PyViewer &self) { return self.viewer.window_height; },
        [](PyViewer &self, int v) { self.viewer.window_height = v; }
      )
      .def_property(
        "min_panel_width",
        [](const PyViewer &self) { return self.viewer.min_panel_width; },
        [](PyViewer &self, float v) { self.viewer.min_panel_width = v; },
        "Narrowest a side panel may be dragged, in font heights."
      )
      .def_property(
        "theme",
        [](const PyViewer &self) { return self.viewer.theme; },
        [](PyViewer &self, mj_kdl::ViewerTheme v) { self.viewer.theme = v; },
        "Theme unless the settings file names another."
      )
      .def_property(
        "ini_path",
        [](const PyViewer &self) { return self.viewer.ini_path; },
        [](PyViewer &self, const std::string &v) { self.viewer.ini_path = v; },
        "Layout and theme file; empty uses Studio's ~/.mujoco.ini."
      )
      .def_property(
        "record_path",
        [](const PyViewer &self) { return self.viewer.record_path; },
        [](PyViewer &self, const std::string &v) { self.viewer.record_path = v; },
        "The Recording panel's starting file."
      )
      .def_property(
        "record_resolution",
        [](const PyViewer &self) { return self.viewer.record_resolution; },
        [](PyViewer &self, mj_kdl::VideoResolution v) { self.viewer.record_resolution = v; },
        "The Recording panel's starting resolution."
      )
      .def_property(
        "record_fps",
        [](const PyViewer &self) { return self.viewer.record_fps; },
        [](PyViewer &self, int v) { self.viewer.record_fps = v; },
        "The Recording panel's starting frame rate."
      )
      .def_property(
        "framing_frames",
        [](const PyViewer &self) { return self.viewer.framing_frames; },
        [](PyViewer &self, int v) { self.viewer.framing_frames = v; },
        "Frames the start camera is re-fitted while the layout settles."
      )
      .def_property(
        "speed_window",
        [](const PyViewer &self) { return self.viewer.speed_window; },
        [](PyViewer &self, double v) { self.viewer.speed_window = v; },
        "The measured speed is sim time over this much wall time [s]."
      )
      .def_property(
        "plugin_max_geoms",
        [](const PyViewer &self) { return self.viewer.plugin_max_geoms; },
        [](PyViewer &self, int v) { self.viewer.plugin_max_geoms = v; },
        "Geoms Studio's ScenePlugins may add per frame."
      )
      .def_property(
        "joint_limit_margin",
        [](const PyViewer &self) { return self.viewer.joint_limit_margin; },
        [](PyViewer &self, double v) { self.viewer.joint_limit_margin = v; },
        "Part of a joint's range counted as near a limit (0..0.5)."
      )
      .def_property(
        "joint_limit_highlight",
        [](const PyViewer &self) { return self.viewer.joint_limit_highlight; },
        [](PyViewer &self, bool v) { self.viewer.joint_limit_highlight = v; },
        "Red sphere on a joint near a limit (window only, never recorded)."
      )
      .def_property(
        "manipulability_ellipsoid",
        [](const PyViewer &self) { return self.viewer.manipulability_ellipsoid; },
        [](PyViewer &self, bool v) { self.viewer.manipulability_ellipsoid = v; },
        "TCP velocity ellipsoid per robot (window only, never recorded)."
      )
      .def_property(
        "manipulability_scale",
        [](const PyViewer &self) { return self.viewer.manipulability_scale; },
        [](PyViewer &self, double v) { self.viewer.manipulability_scale = v; },
        "Drawn size of 1 m/s per rad/s of joint speed [m]."
      );
#endif

#ifdef MJ_KDL_PYTHON_RENDER
    py::enum_<mj_kdl::VideoResolution>(m, "VideoResolution")
      .value("R360p", mj_kdl::VideoResolution::R360p)
      .value("R480p", mj_kdl::VideoResolution::R480p)
      .value("R720p", mj_kdl::VideoResolution::R720p)
      .value("R1080p", mj_kdl::VideoResolution::R1080p)
      .value("R2K", mj_kdl::VideoResolution::R2K)
      .value("R4K", mj_kdl::VideoResolution::R4K);

    py::class_<PyVideoRecorder, std::shared_ptr<PyVideoRecorder>>(
      m,
      "VideoRecorder",
      "The C++ offscreen recorder (Filament) on an Env: an MP4 through ffmpeg, or RGB frames.",
      gc_keeps<PyVideoRecorder, &PyVideoRecorder::owner>(false)
    )
      .def_static(
        "open",
        [](const std::shared_ptr<PyEnv> &env, const std::string &out, int w, int h, int fps) {
            if (out.empty()) throw std::invalid_argument("out_path must be set");
            return PyVideoRecorder::make(env, out, w, h, fps);
        },
        py::arg("env"),
        py::arg("out_path"),
        py::arg("width")  = 1280,
        py::arg("height") = 720,
        py::arg("fps")    = 60,
        "Open a recorder writing an MP4 of the given size."
      )
      .def_static(
        "open_preset",
        [](
          const std::shared_ptr<PyEnv> &env,
          const std::string            &out,
          mj_kdl::VideoResolution       res,
          int                           fps
        ) {
            if (out.empty()) throw std::invalid_argument("out_path must be set");
            // The size init_video_recorder gives a preset, kept so render_rgb knows the frame.
            const int h = static_cast<int>(res);
            const int w = ((h * 16 / 9) + 1) / 2 * 2;
            return PyVideoRecorder::make(env, out, w, h, fps);
        },
        py::arg("env"),
        py::arg("out_path"),
        py::arg("resolution") = mj_kdl::VideoResolution::R720p,
        py::arg("fps")        = 60,
        "Open a recorder writing an MP4 at a 16:9 resolution preset."
      )
      .def_static(
        "open_offscreen",
        [](const std::shared_ptr<PyEnv> &env, int w, int h) {
            return PyVideoRecorder::make(env, "", w, h, 0);
        },
        py::arg("env"),
        py::arg("width"),
        py::arg("height"),
        "Open an offscreen renderer (no video file) for render_rgb()."
      )
      .def(
        "render_rgb",
        &PyVideoRecorder::render_rgb,
        "Render the Env's current state as a (height, width, 3) uint8 array, top row first."
      )
      .def("record_frame", &PyVideoRecorder::record_frame, "Render and append one frame.")
      .def(
        "use_camera",
        &PyVideoRecorder::use_camera,
        py::arg("name") = "",
        "Switch to a named model camera; an empty name returns to the free camera."
      )
      .def(
        "set_free_camera",
        &PyVideoRecorder::set_free_camera,
        py::arg("distance"),
        py::arg("azimuth"),
        py::arg("elevation"),
        py::arg("lookat") = std::array<double, 3>{ 0.0, 0.0, 0.0 },
        "Configure the free camera: distance [m], azimuth and elevation [deg], lookat [m]."
      )
      .def("__enter__", [](const std::shared_ptr<PyVideoRecorder> &self) { return self; })
      .def("__exit__", [](PyVideoRecorder &self, const py::args &) { self.close(); })
      .def("close", &PyVideoRecorder::close, "Finish the video and free the renderer.");
#endif

    m.def(
      "set_log_level",
      &mj_kdl::set_log_level,
      py::arg("level"),
      "Print wrapper messages at level and above; NONE prints nothing."
    );
    m.def("get_log_level", &mj_kdl::get_log_level, "Return the wrapper log threshold.");
}
