# AI Facade Render Maker - SketchUp export helper
# Install: SketchUp > Window > Ruby Console, then paste:  load "C:/path/to/facade_ai_export.rb"
# (or copy the file into your SketchUp Plugins folder and restart SketchUp).
# Run:     Extensions > AI Facade Export
#
# It saves clean, high-resolution PNGs of your model that work well as the "input" image:
#   - sharp, crisp edges kept, soft shadows and textures-on-glass noise removed
#   - optional straight-on front elevation (orthographic) so the AI sees true proportions
#   - export the current view, or every saved Scene (e.g. Front, Left, Perspective)
# Your model, camera and display settings are restored afterwards.

require 'sketchup.rb'

module FacadeAIExport
  VERSION = '1.0'

  def self.export_one(view, path, width, height)
    view.refresh
    view.write_image(
      filename: path, width: width, height: height,
      antialias: true, compression: 0.9, transparent: false
    )
  end

  def self.front_elevation(model)
    view = model.active_view
    bb = model.bounds
    return if bb.empty?
    c = bb.center
    dist = bb.diagonal * 2.0
    eye = Geom::Point3d.new(c.x, c.y - dist, c.z)          # looking along +Y at the front (-Y) face
    cam = Sketchup::Camera.new(eye, c, Geom::Vector3d.new(0, 0, 1))
    cam.perspective = false
    view.camera = cam
    view.zoom_extents
  end

  def self.run
    model = Sketchup.active_model
    view = model.active_view
    prompts = ['Image width (px)', 'Folder', 'What to export', 'Front elevation (orthographic)?', 'Clean for AI (no shadows)?']
    defaults = ['2560', (model.path.empty? ? Dir.home : File.dirname(model.path)), 'Current view', 'No', 'Yes']
    lists = ['', '', 'Current view|All scenes', 'No|Yes', 'Yes|No']
    input = UI.inputbox(prompts, defaults, lists, 'AI Facade Export')
    return unless input
    width = [[input[0].to_i, 640].max, 8000].min
    folder = input[1].to_s
    what, elev, clean = input[2], input[3] == 'Yes', input[4] == 'Yes'
    unless File.directory?(folder)
      UI.messagebox("Folder not found:\n#{folder}")
      return
    end

    ro = model.rendering_options
    si = model.shadow_info
    saved_cam = view.camera
    saved_cam = Sketchup::Camera.new(saved_cam.eye, saved_cam.target, saved_cam.up, saved_cam.perspective?, saved_cam.fov) rescue saved_cam
    saved = { shadows: si['DisplayShadows'], edges: ro['EdgeDisplayMode'], sil: ro['DrawSilhouettes'], bg: ro['BackgroundColor'] }
    base = File.basename(model.path, '.skp')
    base = 'model' if base.empty?
    written = []
    begin
      model.start_operation('AI export setup', true)
      si['DisplayShadows'] = false if clean
      ro['EdgeDisplayMode'] = true
      ro['DrawSilhouettes'] = true
      front_elevation(model) if elev
      ratio = view.vpheight.to_f / [view.vpwidth, 1].max
      height = (width * ratio).round
      if what == 'All scenes' && model.pages.count > 0
        model.pages.each do |page|
          model.pages.selected_page = page
          front_elevation(model) if elev
          name = page.name.gsub(/[^\w\-]+/, '_')
          path = File.join(folder, "#{base}_#{name}.png")
          export_one(view, path, width, height)
          written << path
        end
      else
        path = File.join(folder, "#{base}_view.png")
        export_one(view, path, width, height)
        written << path
      end
    ensure
      si['DisplayShadows'] = saved[:shadows]
      ro['EdgeDisplayMode'] = saved[:edges]
      ro['DrawSilhouettes'] = saved[:sil]
      view.camera = saved_cam
      model.abort_operation
    end
    UI.messagebox("Exported #{written.length} image(s):\n" + written.join("\n") +
                  "\n\nUpload the PNG as the Input image in AI Facade Render Maker.")
  end

  unless file_loaded?(__FILE__)
    UI.menu('Extensions').add_item('AI Facade Export') { FacadeAIExport.run }
    file_loaded(__FILE__)
  end
end
